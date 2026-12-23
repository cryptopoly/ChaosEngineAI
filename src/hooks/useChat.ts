import { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { chatErrorText } from "../features/chat/chatErrors";
import { DraftText } from "../features/chat/draftText";
import { ChatTurns, shownBusyChat, type ChatTurn } from "../features/chat/chatTurns";
import {
  addMessageVariant,
  checkBackend,
  createSession,
  deleteSession,
  deleteSessionDocument,
  delveMessage,
  forkChatSession,
  generateChatStream,
  getTauriBackendInfo,
  restartManagedBackend,
  uploadSessionDocument,
  updateSession,
} from "../api";
import {
  isUnsavedEmptySession,
  retryTurn,
  updateSessionCopy,
  upsertSession,
  sortSessions,
  titleFromPrompt,
  syncRuntime,
} from "../utils";
import {
  loadedModelMatchesRuntimeProfile,
  resolveChatRuntimeProfile,
} from "../utils/chatRuntime";
import { appConfirm } from "../utils/appConfirm";
import { CHAT_IMAGE_TYPES } from "../utils/chatImageTypes";
import { sanitizeSpeculativeSelection } from "../components/runtimeSupport";
import { readKvStrategyOverride } from "../features/chat/kvStrategyOverride";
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
import { readSamplerOverrides, samplerPayload } from "../features/chat/samplerOverrides";
import { readTemperatureOverride } from "../features/chat/temperatureOverride";
import { upsertPlan, applyToolProgress, upsertToolCall } from "../features/chat/studioChat";
import { readChatSkillsEnabled } from "../features/chat/skillsChat";
import { useDetachedTurn } from "../features/chat/detachedTurn";
import type {
  ChatMessage,
  ChatSession,
  ChatThinkingMode,
  LaunchPreferences,
  LoadModelActionResult,
  ModelVariant,
  TabId,
  UpdateSessionPayload,
  WarmModel,
  WorkspaceData,
} from "../types";
import type { ChatModelOption } from "../types/chat";


function readSamplerPayload(sessionId: string | null | undefined): Record<string, unknown> {
  return samplerPayload(readSamplerOverrides(sessionId));
}

export interface SendMessageOptions {
  /** Sent from a voice call: spoken-style answer, no thinking pass. */
  voice?: boolean;
  /** The message at ``index`` of ``thread`` is sent once more. The thread comes back when no reply takes its place. */
  retry?: { thread: ChatMessage[]; index: number };
}

type RestoreMessagePayload = UpdateSessionPayload & { restoreMessage: { message: ChatMessage; before: string[] } };

export const VOICE_CALL_PROMPT =
  "You are talking with the user by voice and your reply will be read aloud. " +
  "Answer in short, natural spoken sentences. Do not use markdown, lists, tables, code blocks or emoji " +
  "unless the user asks for them.";

export function useChat(
  workspace: WorkspaceData,
  setWorkspace: React.Dispatch<React.SetStateAction<WorkspaceData>>,
  backendOnline: boolean,
  setBackendOnline: (online: boolean) => void,
  setError: (msg: string | null) => void,
  launchSettings: LaunchPreferences,
  setActiveTab: (tab: TabId) => void,
  handleLoadModel: (payload: {
    modelRef: string;
    modelName?: string;
    canonicalRepo?: string | null;
    source?: string;
    backend?: string;
    path?: string;
    nextTab?: TabId;
    busyLabel?: string;
    cacheBits?: number;
    fp16Layers?: number;
    fusedAttention?: boolean;
    cacheStrategy?: string;
    fitModelInMemory?: boolean;
    contextTokens?: number;
    speculativeDecoding?: boolean;
    treeBudget?: number;
    vision?: boolean;
  }) => Promise<LoadModelActionResult>,
  defaultChatVariant: ModelVariant | null,
  threadModelOptions: ChatModelOption[],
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

  function sessionModelPayload(session?: ChatSession | null) {
    if (session?.modelRef) {
      return {
        modelRef: session.modelRef,
        modelName: session.model,
        canonicalRepo: session.canonicalRepo ?? undefined,
        source: session.modelSource ?? "catalog",
        path: session.modelPath ?? undefined,
        backend: session.modelBackend ?? "auto",
      };
    }
    if (workspace.runtime.loadedModel) {
      return {
        modelRef: workspace.runtime.loadedModel.ref,
        modelName: workspace.runtime.loadedModel.name,
        canonicalRepo: workspace.runtime.loadedModel.canonicalRepo ?? undefined,
        source: workspace.runtime.loadedModel.source,
        path: workspace.runtime.loadedModel.path ?? undefined,
        backend: workspace.runtime.loadedModel.backend,
      };
    }
    if (defaultChatVariant) {
      return {
        modelRef: defaultChatVariant.id,
        modelName: defaultChatVariant.name,
        canonicalRepo: defaultChatVariant.repo,
        source: "catalog",
        backend: defaultChatVariant.backend,
      };
    }
    return null;
  }

  function showMessages(sessionId: string, messages: ChatMessage[]) {
    setWorkspace((current) => ({
      ...current,
      chatSessions: current.chatSessions.map((s) => (s.id === sessionId ? { ...s, messages } : s)),
    }));
  }

  async function persistSessionChanges(sessionId: string, patch: Partial<ChatSession>) {
    const currentSession = workspace.chatSessions.find((session) => session.id === sessionId);
    const skipBackendPersist = currentSession ? isUnsavedEmptySession(currentSession) : sessionId.startsWith("draft-");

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
      setError(actionError instanceof Error ? actionError.message : "Failed to update thread.");
    }
  }

  async function handleCreateSession() {
    const loaded = workspace.runtime.loadedModel;
    // The loaded model before the open thread's: with another one, the first message would swap models (SC-16).
    const fallbackModel = sessionModelPayload(loaded ? null : activeChat);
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
      setError("Failed to delete session.");
    }
  }

  async function handleSelectThreadModel(nextKey: string) {
    const nextOption = threadModelOptions.find((option) => option.key === nextKey);
    if (!activeChat || !nextOption) return;
    const sanitizedSpeculative = sanitizeSpeculativeSelection({
      dflashInfo: workspace.system.dflash,
      tensorfoldInfo: workspace.system.tensorfold,
      mtplxInfo: workspace.system.mtplx,
      selectedBackend: nextOption.backend,
      modelRef: nextOption.modelRef,
      canonicalRepo: nextOption.canonicalRepo ?? null,
      modelName: nextOption.model,
      speculativeDecoding: activeChat.speculativeDecoding ?? launchSettings.speculativeDecoding,
      treeBudget: activeChat.treeBudget ?? launchSettings.treeBudget,
    });
    await persistSessionChanges(activeChat.id, {
      model: nextOption.model,
      modelRef: nextOption.modelRef,
      canonicalRepo: nextOption.canonicalRepo ?? null,
      modelSource: nextOption.source,
      modelPath: nextOption.path ?? null,
      modelBackend: nextOption.backend,
      speculativeDecoding: sanitizedSpeculative.speculativeDecoding,
      dflashDraftModel: null,
      treeBudget: sanitizedSpeculative.treeBudget,
      updatedAt: new Date().toLocaleString(),
    });
  }

  async function handleLoadActiveThreadModel() {
    await loadThreadModel(activeChat, activeRuntimeProfile);
  }

  /** "Load again" after the engine of a thread's model ended by itself. */
  async function handleLoadStoppedModel() {
    const session = workspace.chatSessions.find((item) => item.id === stoppedModel?.sessionId) ?? activeChat;
    if (session) handleSetActiveChatId(session.id);
    await loadThreadModel(session, resolveChatRuntimeProfile(session, launchSettings));
  }

  async function loadThreadModel(session: ChatSession | undefined, profile: typeof activeRuntimeProfile) {
    const modelSelection = sessionModelPayload(session);
    if (!modelSelection) {
      setError("Choose a model for this thread before loading it.");
      return;
    }
    await handleLoadModel({
      modelRef: modelSelection.modelRef,
      modelName: modelSelection.modelName,
      canonicalRepo: modelSelection.canonicalRepo,
      source: modelSelection.source,
      backend: modelSelection.backend,
      path: modelSelection.path,
      cacheBits: profile.cacheBits,
      fp16Layers: profile.fp16Layers,
      fusedAttention: profile.fusedAttention,
      cacheStrategy: profile.cacheStrategy,
      fitModelInMemory: profile.fitModelInMemory,
      contextTokens: profile.contextTokens,
      speculativeDecoding: profile.speculativeDecoding,
      treeBudget: profile.treeBudget,
      vision: profile.vision,
      nextTab: "chat",
    });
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
    try {
      showSaved(await updateSession(chatId, { deleteMessage: id }));
    } catch (err) {
      setError(err instanceof Error ? err.message : "The message was not deleted");
      return null;
    }
    return () => {
      const undo: RestoreMessagePayload = { restoreMessage: { message, before: earlier.flatMap((m) => m.id ?? []) } };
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
      setError(err instanceof Error ? err.message : "Variant generation failed");
    }
  }

  async function handleDelveMessage(messageIndex: number): Promise<void> {
    // Phase 3.6: ask the loaded model to re-read its own answer with a
    // reviewer's framing. Result attaches as a "Delve critique" variant
    // on the message so the existing variant card surfaces it.
    if (!activeChat) return;
    if (messageIndex < 0 || messageIndex >= activeChat.messages.length) return;
    try {
      const updated = await delveMessage(activeChat.id, messageIndex, shownId(messageIndex));
      setWorkspace((current) => ({
        ...current,
        chatSessions: updateSessionCopy(current.chatSessions, updated),
      }));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delve failed");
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
    try {
      const fork = await forkChatSession(activeChat.id, index, shownId(index));
      setWorkspace((current) => ({
        ...current,
        chatSessions: upsertSession(current.chatSessions, fork),
      }));
      setActiveChatId(fork.id);
      setThreadTitleDraft(fork.title);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Fork failed");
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

  const DOC_EXTENSIONS = new Set([
    "pdf", "txt", "md", "rst", "csv", "json", "yaml", "yml", "toml",
    "py", "js", "ts", "tsx", "jsx", "rs", "go", "java", "c", "cpp",
    "h", "hpp", "rb", "php", "swift", "kt", "html", "css", "sh",
  ]);

  async function handleChatFileDrop(files: FileList) {
    if (!files?.length || !activeChat) return;
    for (const file of Array.from(files)) {
      if (file.type.startsWith("image/")) {
        const loaded = workspace.runtime.loadedModel;
        // A GGUF loaded with Vision off keeps the image: the composer offers to reload with Vision on.
        const visionOff = Boolean(loaded?.visionAvailable && !loaded.visionEnabled);
        if (!CHAT_IMAGE_TYPES.includes(file.type) || (loaded?.capabilities?.supportsVision === false && !visionOff)) {
          setError(`The loaded model cannot read ${file.name}`);
          continue;
        }
        if (file.size > 10 * 1024 * 1024) {
          setError("Image must be under 10MB");
          continue;
        }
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
        const ext = (file.name.split(".").pop() ?? "").toLowerCase();
        if (!DOC_EXTENSIONS.has(ext)) {
          setError(`Unsupported file type: .${ext}`);
          continue;
        }
        try {
          await uploadSessionDocument(activeChat.id, file);
        } catch (err) {
          setError(err instanceof Error ? err.message : "Upload failed");
        }
      }
    }
    await refreshWorkspace(activeChat.id);
  }

  /** Load the model a message needs. Stop ends the load, which then counts as not loaded, without an error. */
  async function loadForTurn(turn: ChatTurn, payload: Parameters<typeof handleLoadModel>[0]) {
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
    const threadModel = sessionModelPayload(activeChat);
    const { retry } = options;
    const fromComposer = !retry && !options.voice; // typed there, or dictated into it
    const messageId = newMessageId();
    // What waits in the composer goes with the message written there, not with one sent again.
    const pendingImagesSnapshot = retry ? [] : [...pendingImages];
    const loadedIdentifiers = [
      workspace.runtime.loadedModel?.ref,
      workspace.runtime.loadedModel?.canonicalRepo,
      workspace.runtime.loadedModel?.runtimeTarget,
      workspace.runtime.loadedModel?.path,
    ].filter(Boolean);
    const threadIdentifiers = [threadModel?.modelRef, threadModel?.canonicalRepo, threadModel?.path].filter(Boolean);
    const threadModelAlreadyLoaded =
      threadIdentifiers.length > 0 &&
      threadIdentifiers.some((identifier) => loadedIdentifiers.includes(identifier));
    const shouldLoadThreadModel =
      threadModel &&
      (!workspace.runtime.loadedModel ||
        !threadModelAlreadyLoaded ||
        !activeRuntimeProfileMatchesLaunchSettings);
    const requiresPreload = shouldLoadThreadModel || (!workspace.runtime.loadedModel && Boolean(defaultChatVariant));
    // Always show the user message immediately — even when a model
    // preload is needed.  The assistant placeholder is added later
    // when streaming actually begins.
    const optimisticTurnAdded = Boolean(sendingSessionId);
    let streamStarted = false;

    // The turn never started (its model did not load, or the backend did not take the message): the message goes back
    // to the composer, before what was typed there meanwhile, and a retried reply back to its thread.
    const takeBackTurn = (sessionId = optimisticTurnAdded ? sendingSessionId : null) => {
      if (retry) {
        if (sessionId) showMessages(sessionId, retry.thread);
        return;
      }
      if (sessionId) rollbackOptimisticTurn(setWorkspace, sessionId, messageId);
      if (fromComposer) setDraftMessage((typed) => (typed.trim() ? `${rawPrompt}\n\n${typed}` : rawPrompt));
      setPendingImages((added) => [...pendingImagesSnapshot, ...added]);
    };

    if (fromComposer) setDraftMessage("");
    if (!retry) setPendingImages([]);
    const turn = turns.begin(sendingSessionId, Boolean(retry));
    setStoppedSessionId((stopped) => (stopped === sendingSessionId ? null : stopped));
    setStoppedModel(null);
    setError(null);

    if (optimisticTurnAdded && sendingSessionId) {
      appendOptimisticTurn(setWorkspace, sendingSessionId, trimmed, messageId, retry?.thread.slice(0, retry.index));
    }

    const { online: isOnline, startupError } = await ensureBackendAvailable(sendingSessionId ?? undefined);

    if (!isOnline) {
      // Shown in the thread in place of a reply. It used to speak of "the desktop shell", "this local
      // fallback" and "the FastAPI sidecar", which told a user nothing about what to do.
      const offlineMessage = startupError
        ? `The backend is not answering, so this message did not reach a model. It could not be restarted: ${startupError}`
        : "The backend is not answering, so this message did not reach a model. Send it again when the notice at the top of the page has cleared.";
      if (startupError) {
        setError(`API service restart failed: ${startupError}`);
      }
      if (retry) {
        takeBackTurn();
        if (!startupError) setError(offlineMessage);
      } else if (optimisticTurnAdded && sendingSessionId) {
        replaceOptimisticAssistant(setWorkspace, sendingSessionId, trimmed, messageId, offlineMessage);
        setActiveChatId(sendingSessionId);
      } else {
        const fallbackSession = activeChat ?? {
          id: `local-${Date.now()}`,
          title: titleFromPrompt(trimmed, workspace.chatSessions),
          updatedAt: new Date().toLocaleString(),
          model: threadModel?.modelName ?? "Choose a model",
          modelRef: threadModel?.modelRef ?? null,
          canonicalRepo: threadModel?.canonicalRepo ?? null,
          modelSource: threadModel?.source ?? "catalog",
          modelPath: threadModel?.path ?? null,
          modelBackend: threadModel?.backend ?? "auto",
          thinkingMode: activeThinkingMode,
          cacheLabel: launchCacheLabel,
          cacheStrategy: launchSettings.cacheStrategy,
          cacheBits: launchSettings.cacheBits,
          fp16Layers: launchSettings.fp16Layers,
          fusedAttention: launchSettings.fusedAttention,
          fitModelInMemory: launchSettings.fitModelInMemory,
          contextTokens: launchSettings.contextTokens,
          speculativeDecoding: launchSettings.speculativeDecoding,
          dflashDraftModel: null,
          treeBudget: launchSettings.treeBudget,
          messages: [],
        };
        const updatedSession: ChatSession = {
          ...fallbackSession,
          updatedAt: new Date().toLocaleString(),
          messages: [
            ...fallbackSession.messages,
            { role: "user", text: trimmed, metrics: null },
            {
              role: "assistant",
              text: offlineMessage,
              metrics: null,
            },
          ],
        };
        setWorkspace((current) => ({ ...current, chatSessions: upsertSession(current.chatSessions, updatedSession) }));
        setActiveChatId(updatedSession.id);
      }
      turns.end(turn);
      return;
    }

    try {
      let sessionId = activeChat?.id;
      const needsProfileReload = threadModelAlreadyLoaded && !activeRuntimeProfileMatchesLaunchSettings;

      if (shouldLoadThreadModel && threadModel) {
        const loadResult = await loadForTurn(turn, {
          modelRef: threadModel.modelRef,
          modelName: threadModel.modelName,
          canonicalRepo: threadModel.canonicalRepo,
          source: threadModel.source,
          backend: threadModel.backend,
          path: threadModel.path,
          cacheBits: activeRuntimeProfile.cacheBits,
          fp16Layers: activeRuntimeProfile.fp16Layers,
          fusedAttention: activeRuntimeProfile.fusedAttention,
          cacheStrategy: activeRuntimeProfile.cacheStrategy,
          fitModelInMemory: activeRuntimeProfile.fitModelInMemory,
          contextTokens: activeRuntimeProfile.contextTokens,
          speculativeDecoding: activeRuntimeProfile.speculativeDecoding,
          treeBudget: activeRuntimeProfile.treeBudget,
          vision: activeRuntimeProfile.vision,
          busyLabel: needsProfileReload ? "Reloading model for updated launch settings..." : undefined,
        });
        if (!loadResult.ok) {
          takeBackTurn();
          return;
        }
      } else if (!workspace.runtime.loadedModel && defaultChatVariant) {
        const loadResult = await loadForTurn(turn, {
          modelRef: defaultChatVariant.id,
          modelName: defaultChatVariant.name,
          canonicalRepo: defaultChatVariant.repo,
          source: "catalog",
          backend: defaultChatVariant.backend,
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
      }

      // Phase 2.12: when a warm-model override is selected for the next
      // turn, take its identity instead of the session default. The
      // `oneTurnOverride: true` flag tells the backend not to persist
      // the override onto the session, so the thread reverts to its
      // default model on the next plain message.
      const overrideWarm = oneTurnOverride;
      const useOverride = Boolean(overrideWarm && overrideWarm.ref !== threadModel?.modelRef);
      const streamPayload = {
        sessionId,
        title: threadTitleDraft.trim() || activeChat?.title,
        prompt: trimmed,
        messageId,
        replaces: retry?.thread.slice(retry.index).flatMap((message) => message.id ?? []),
        images: pendingImagesSnapshot.length > 0 ? pendingImagesSnapshot : undefined,
        modelRef: useOverride ? overrideWarm!.ref : threadModel?.modelRef,
        modelName: useOverride ? overrideWarm!.name : threadModel?.modelName,
        canonicalRepo: useOverride ? undefined : threadModel?.canonicalRepo,
        source: useOverride ? undefined : threadModel?.source,
        path: useOverride ? undefined : threadModel?.path,
        backend: useOverride ? overrideWarm!.engine : threadModel?.backend,
        oneTurnOverride: useOverride || undefined,
        // Voice calls answer without a thinking pass so speech starts quickly.
        thinkingMode: options.voice ? "off" : activeThinkingMode,
        voiceTurn: options.voice || undefined,
        reasoningEffort: activeThinkingMode === "auto" && !options.voice ? readReasoningEffort(sessionId) : undefined,
        temperature: readTemperatureOverride(sessionId) ?? launchSettings.temperature,
        maxTokens: launchSettings.maxTokens,
        // Phase 2.2: per-thread sampler overrides. Backend ignores fields
        // it doesn't recognise so this is forward-compatible.
        ...readSamplerPayload(sessionId),
        // Phase 3.3: when advanced-mode logprobs is on, ask llama-server
        // for top-5 alternatives per token. Default off.
        ...(workspace.settings?.advancedLogprobs ? { logprobs: 5 } : {}),
        systemPrompt: options.voice ? VOICE_CALL_PROMPT : undefined,
        // Phase 3.2: per-thread KV strategy override. Falls through to
        // the session's runtime profile when no override is set.
        ...(() => {
          const kvOverride = readKvStrategyOverride(sessionId);
          if (!kvOverride) {
            return {
              cacheBits: activeRuntimeProfile.cacheBits,
              cacheStrategy: activeRuntimeProfile.cacheStrategy,
            };
          }
          return {
            cacheBits: kvOverride.bits,
            cacheStrategy: kvOverride.strategy,
          };
        })(),
        fp16Layers: activeRuntimeProfile.fp16Layers,
        fusedAttention: activeRuntimeProfile.fusedAttention,
        fitModelInMemory: activeRuntimeProfile.fitModelInMemory,
        contextTokens: activeRuntimeProfile.contextTokens,
        speculativeDecoding: activeRuntimeProfile.speculativeDecoding,
        treeBudget: activeRuntimeProfile.treeBudget,
        vision: activeRuntimeProfile.vision,
        enableTools: enableTools || undefined,
        skills: readChatSkillsEnabled(sessionId ?? sendingSessionId) || undefined,
      };

      const streamingChatId = sessionId ?? sendingSessionId;
      if (streamingChatId && (!optimisticTurnAdded || streamingChatId !== sendingSessionId)) {
        appendOptimisticTurn(setWorkspace, streamingChatId, trimmed, messageId, retry?.thread.slice(0, retry.index));
      }

      if (turn.stopping) { // before there was a stream to end
        takeBackTurn(streamingChatId);
        return;
      }
      const streamAbort = new AbortController();
      turn.stream = streamAbort;
      streamStarted = true;
      let hasWords = false;
      /** The backend's saved copy in the place of the shown one. A chat deleted meanwhile stays gone. */
      const withSaved = (sessions: ChatSession[], saved: ChatSession) => (
        sessions.some((s) => s.id === streamingChatId) ? upsertSession(sessions, saved) : sessions
      );
      const patchStreamingAssistant = (patch: (message: ChatMessage) => ChatMessage) => {
        if (!streamingChatId) return;
        setWorkspace((current) => ({
          ...current,
          chatSessions: current.chatSessions.map((s) => {
            if (s.id !== streamingChatId) return s;
            const msgs = [...s.messages];
            const last = msgs[msgs.length - 1];
            if (last?.role === "assistant") msgs[msgs.length - 1] = patch(last);
            return { ...s, messages: msgs };
          }),
        }));
      };
      /** The reply ends here without the backend's saved copy: what there is of it is marked as cut, and a bubble that
       * is still empty goes. The user's message stays. A retry without words leaves the thread as it was. */
      const endBubble = (cut: NonNullable<ChatMessage["cut"]>) => {
        if (!streamingChatId) return;
        if (retry && !hasWords) {
          showMessages(streamingChatId, retry.thread);
          return;
        }
        setWorkspace((current) => ({
          ...current,
          chatSessions: current.chatSessions.map((s) => {
            const last = s.messages[s.messages.length - 1];
            if (s.id !== streamingChatId || last?.role !== "assistant") return s;
            const empty = !last.text && !last.reasoning && !last.toolCalls?.length && !last.studioPlans?.length;
            return { ...s, messages: [...s.messages.slice(0, -1), ...(empty ? [] : [{ ...last, cut }])] };
          }),
        }));
      };
      await generateChatStream(streamPayload, {
        onToolCallStart: (toolCall) => {
          patchStreamingAssistant((m) => ({ ...m, toolCalls: upsertToolCall(m.toolCalls, toolCall) }));
        },
        onToolCallProgress: (progress) => {
          patchStreamingAssistant((m) => ({ ...m, toolCalls: applyToolProgress(m.toolCalls, progress) }));
        },
        onToolCallResult: (toolCall) => {
          patchStreamingAssistant((m) => ({ ...m, toolCalls: upsertToolCall(m.toolCalls, toolCall) }));
        },
        onStudioPlan: (plan) => {
          patchStreamingAssistant((m) => ({ ...m, studioPlans: upsertPlan(m.studioPlans, plan) }));
        },
        onStudioPlanResolved: (plan) => {
          patchStreamingAssistant((m) => ({ ...m, studioPlans: upsertPlan(m.studioPlans, plan) }));
        },
        onToken: (token) => {
          hasWords ||= Boolean(token.trim());
          if (streamingChatId) {
            setWorkspace((current) => ({
              ...current,
              chatSessions: current.chatSessions.map((s) => {
                if (s.id !== streamingChatId) return s;
                const msgs = [...s.messages];
                const last = msgs[msgs.length - 1];
                if (last?.role === "assistant") {
                  msgs[msgs.length - 1] = { ...last, text: last.text + token };
                }
                return { ...s, messages: msgs };
              }),
            }));
          }
        },
        onReasoning: (reasoning) => {
          if (streamingChatId) {
            setWorkspace((current) => ({
              ...current,
              chatSessions: current.chatSessions.map((s) => {
                if (s.id !== streamingChatId) return s;
                const msgs = [...s.messages];
                const last = msgs[msgs.length - 1];
                if (last?.role === "assistant") {
                  msgs[msgs.length - 1] = {
                    ...last,
                    reasoning: `${last.reasoning ?? ""}${reasoning}`,
                    reasoningDone: false,
                  };
                }
                return { ...s, messages: msgs };
              }),
            }));
          }
        },
        onTokenLogprobs: (entries) => {
          // Phase 3.3: append entries to the streaming assistant
          // message's tokenLogprobs array so the hover overlay can
          // resolve per-token alternatives once streaming finishes.
          if (!streamingChatId || entries.length === 0) return;
          setWorkspace((current) => ({
            ...current,
            chatSessions: current.chatSessions.map((s) => {
              if (s.id !== streamingChatId) return s;
              const msgs = [...s.messages];
              const last = msgs[msgs.length - 1];
              if (last?.role === "assistant") {
                msgs[msgs.length - 1] = {
                  ...last,
                  tokenLogprobs: [...(last.tokenLogprobs ?? []), ...entries],
                };
              }
              return { ...s, messages: msgs };
            }),
          }));
        },
        onReasoningDone: () => {
          if (streamingChatId) {
            setWorkspace((current) => ({
              ...current,
              chatSessions: current.chatSessions.map((s) => {
                if (s.id !== streamingChatId) return s;
                const msgs = [...s.messages];
                const last = msgs[msgs.length - 1];
                if (last?.role === "assistant") {
                  msgs[msgs.length - 1] = { ...last, reasoningDone: true };
                }
                return { ...s, messages: msgs };
              }),
            }));
          }
        },
        onPhase: (phase, _ttftSeconds) => {
          if (!streamingChatId) return;
          setWorkspace((current) => ({
            ...current,
            chatSessions: current.chatSessions.map((s) => {
              if (s.id !== streamingChatId) return s;
              const msgs = [...s.messages];
              const last = msgs[msgs.length - 1];
              if (last?.role === "assistant") {
                msgs[msgs.length - 1] = { ...last, streamPhase: phase };
              }
              return { ...s, messages: msgs };
            }),
          }));
        },
        onAdvice: (advice) => {
          if (!streamingChatId) return;
          setWorkspace((current) => ({
            ...current,
            chatSessions: current.chatSessions.map((s) => {
              if (s.id !== streamingChatId) return s;
              const msgs = [...s.messages];
              const last = msgs[msgs.length - 1];
              if (last?.role === "assistant") {
                msgs[msgs.length - 1] = { ...last, busyAdvice: advice };
              }
              return { ...s, messages: msgs };
            }),
          }));
        },
        onPanic: (signal) => {
          // Phase 2.0.5-G: stash the panic signal on the streaming
          // assistant message so ChatTab can render a non-blocking
          // banner. Generation continues — the user decides whether
          // to cancel.
          if (!streamingChatId) return;
          setWorkspace((current) => ({
            ...current,
            chatSessions: current.chatSessions.map((s) => {
              if (s.id !== streamingChatId) return s;
              const msgs = [...s.messages];
              const last = msgs[msgs.length - 1];
              if (last?.role === "assistant") {
                msgs[msgs.length - 1] = { ...last, panic: signal };
              }
              return { ...s, messages: msgs };
            }),
          }));
        },
        onThermalWarning: (signal) => {
          // Phase 2.0.5-I: stash thermal warning on the streaming
          // assistant message. Same banner pattern as panic.
          if (!streamingChatId) return;
          setWorkspace((current) => ({
            ...current,
            chatSessions: current.chatSessions.map((s) => {
              if (s.id !== streamingChatId) return s;
              const msgs = [...s.messages];
              const last = msgs[msgs.length - 1];
              if (last?.role === "assistant") {
                msgs[msgs.length - 1] = { ...last, thermalWarning: signal };
              }
              return { ...s, messages: msgs };
            }),
          }));
        },
        onDone: (response) => {
          // Phase 2.12: clear the one-turn override now that this turn
          // has finished — next plain message reverts to the session
          // default. Preserves "one-turn" semantics.
          setOneTurnOverride(null);
          setWorkspace((current) =>
            syncRuntime(
              { ...current, chatSessions: withSaved(current.chatSessions, response.session) },
              response.runtime,
            ),
          );
          // The person may have opened another chat meanwhile, and stays there.
          setActiveChatId((current) => (current === streamingChatId ? response.session.id : current));
        },
        onNotSaved: () => {
          setError(t("replyFailed.notSaved", {
            defaultValue: "Your chats cannot be saved. The disk may be full. Free some space before you close the app.",
          }));
        },
        // Stopped by the user (the Stop button, or the backend saying so): not an error.
        onCancelled: () => {
          endBubble({ reason: "stopped" });
        },
        onError: (detail, failure) => {
          if (failure.kind === "refused") {
            setError(chatErrorText(detail));
            takeBackTurn(streamingChatId);
            return;
          }
          const { session, runtime, modelStopped } = failure;
          if (modelStopped && streamingChatId) setStoppedModel({ name: modelStopped, sessionId: streamingChatId });
          else if (failure.kind === "silent") setError(t("replyFailed.silent", {
            defaultValue: "Nothing came from the model for a long time, so the reply was ended.",
          }));
          else if (failure.kind === "cut") setError(t("replyFailed.cut", {
            defaultValue: "The connection to the backend closed before the reply was finished.",
          }));
          else setError(chatErrorText(detail));
          if (session) {
            setWorkspace((current) => ({ ...current, chatSessions: withSaved(current.chatSessions, session) }));
          } else {
            endBubble({ reason: "failed" });
          }
          if (runtime) setWorkspace((current) => syncRuntime(current, runtime));
        },
      }, streamAbort);
    } catch (actionError) {
      // Aborted by user — not a real error
      if (actionError instanceof DOMException && actionError.name === "AbortError") {
        if (!streamStarted) takeBackTurn();
        return;
      }
      if (!streamStarted) takeBackTurn();
      const detail = actionError instanceof Error ? actionError.message : "Unknown error";
      if (detail.includes("Load a model") || detail.includes("409")) {
        setError("No model is loaded. Select a model and try again.");
      } else {
        setError(chatErrorText(detail));
      }
      if (sendingSessionId && streamStarted && !retry) {
        setWorkspace((current) => ({
          ...current,
          chatSessions: current.chatSessions.map((s) => {
            if (s.id !== sendingSessionId) return s;
            let msgs = [...s.messages];
            // Remove the empty assistant placeholder, but keep the user message
            if (msgs.length > 0 && msgs[msgs.length - 1].role === "assistant" && !msgs[msgs.length - 1].text) {
              msgs = msgs.slice(0, -1);
            }
            return { ...s, messages: msgs };
          }),
        }));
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
    activeRuntimeProfileMatchesLaunchSettings,
    sessionModelPayload,
    persistSessionChanges,
    handleCreateSession,
    handleRenameActiveThread,
    handleToggleThreadPin,
    handleThinkingModeChange,
    handleDeleteSession,
    handleSelectThreadModel,
    handleLoadActiveThreadModel,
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
    deleteSessionDocument,
    oneTurnOverride,
    setOneTurnOverride,
  };
}
