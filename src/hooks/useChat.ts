import { useEffect, useRef, useState } from "react";
import { chatErrorText } from "../features/chat/chatErrors";
import { promptEvalTimeoutMs } from "./promptEvalWatchdog";
import {
  addMessageVariant,
  cancelChatGeneration,
  cancelModelLoad,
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
  uploadStoryboardMedia,
  updateSession,
} from "../api";
import {
  isUnsavedEmptySession,
  upsertSession,
  sortSessions,
  titleFromPrompt,
  syncRuntime,
} from "../utils";
import {
  loadedModelMatchesRuntimeProfile,
  resolveChatRuntimeProfile,
} from "../utils/chatRuntime";
import { isChatSong, songReference } from "../utils/chatSongs";
import { CHAT_IMAGE_TYPES } from "../utils/chatImageTypes";
import { sanitizeSpeculativeSelection } from "../components/runtimeSupport";
import { readKvStrategyOverride } from "../features/chat/kvStrategyOverride";
import {
  appendOptimisticTurn,
  followTitle,
  mergeSessionMetadata,
  replaceOptimisticAssistant,
  rollbackOptimisticTurn,
} from "../features/chat/optimisticTurns";
import { readReasoningEffort } from "../features/chat/reasoningEffort";
import { readSamplerOverrides, samplerPayload } from "../features/chat/samplerOverrides";
import { readTemperatureOverride } from "../features/chat/temperatureOverride";
import {
  readStudioAutoApprove,
  readStudioToolsEnabled,
  upsertPlan,
  applyToolProgress,
  upsertToolCall,
  writeStudioAutoApprove,
  writeStudioToolsEnabled,
} from "../features/chat/studioChat";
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
}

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
) {
  const [activeChatId, setActiveChatId] = useState("");
  const [threadTitleDraft, setThreadTitleDraft] = useState("");
  const [draftMessage, setDraftMessage] = useState("");
  const [chatBusySessionId, setChatBusySessionId] = useState<string | null>(null);
  const [pendingImages, setPendingImages] = useState<string[]>([]);
  const [enableTools, setEnableTools] = useState(false);
  // D-60: the Studio tools switch, remembered across launches (off by default).
  const [studioTools, setStudioToolsState] = useState(readStudioToolsEnabled);
  const setStudioTools = (enabled: boolean) => {
    writeStudioToolsEnabled(enabled);
    setStudioToolsState(enabled);
  };
  const chatScrollRef = useRef<HTMLDivElement>(null);
  const streamAbortRef = useRef<AbortController | null>(null);
  // A model load started by the message being sent: Stop has no reply to cancel yet, so it ends the load.
  const turnLoadRef = useRef({ loading: false, stopped: false });
  // Phase 2.12: one-turn model override. Survives across re-renders so
  // the ChatComposer dropdown can pre-select; cleared in onDone after
  // a successful turn so the next plain message goes back to the
  // session default. Nulling pre-stream cancels also clears it.
  const [oneTurnOverride, setOneTurnOverride] = useState<WarmModel | null>(null);
  // Phase 2.0.5-A: stuck prompt-eval watchdog. Fires if a generation lingers
  // in `prompt_eval` past PROMPT_EVAL_TIMEOUT_MS without producing the first
  // token — which usually means the model wedged on a too-long context, an
  // OOM hang, or a thermal-throttled prefill. We cancel via the existing
  // backend cancel endpoint and surface a diagnostic error to the user.
  const promptEvalTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const sortedChatSessions = sortSessions(workspace.chatSessions).filter((session) => !isUnsavedEmptySession(session));
  const activeChat = workspace.chatSessions.find((session) => session.id === activeChatId) ?? sortedChatSessions[0];
  // S-J: a studio turn of this thread that runs on after a window reload: its waiting cards show again, the
  // thread counts as busy (Stop cancels it) and the reply is loaded when it is saved.
  const detachedTurn = useDetachedTurn(activeChat, chatBusySessionId, (sessionId) => void refreshWorkspace(sessionId));
  const busySessionId = chatBusySessionId ?? detachedTurn?.sessionId ?? null;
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

  function appendOptimisticTurnLocal(sessionId: string, prompt: string) {
    appendOptimisticTurn(setWorkspace, sessionId, prompt);
  }

  function replaceOptimisticAssistantLocal(sessionId: string, prompt: string, text: string) {
    replaceOptimisticAssistant(setWorkspace, sessionId, prompt, text);
  }

  function rollbackOptimisticTurnLocal(sessionId: string, prompt: string) {
    rollbackOptimisticTurn(setWorkspace, sessionId, prompt);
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
        chatSessions: upsertSession(current.chatSessions, session),
      }));
    } catch (actionError) {
      setError(actionError instanceof Error ? actionError.message : "Failed to update thread.");
    }
  }

  async function handleCreateSession() {
    const fallbackModel = sessionModelPayload(activeChat);
    const loaded = workspace.runtime.loadedModel;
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
      writeStudioAutoApprove(sessionId, false);
      setWorkspace((current) => ({
        ...current,
        chatSessions: current.chatSessions.filter((s) => s.id !== sessionId),
      }));
      if (activeChatId === sessionId) {
        const remaining = workspace.chatSessions.filter((s) => s.id !== sessionId);
        setActiveChatId(remaining[0]?.id ?? "");
      }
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
    const modelSelection = sessionModelPayload(activeChat);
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
      cacheBits: activeRuntimeProfile.cacheBits,
      fp16Layers: activeRuntimeProfile.fp16Layers,
      fusedAttention: activeRuntimeProfile.fusedAttention,
      cacheStrategy: activeRuntimeProfile.cacheStrategy,
      fitModelInMemory: activeRuntimeProfile.fitModelInMemory,
      contextTokens: activeRuntimeProfile.contextTokens,
      speculativeDecoding: activeRuntimeProfile.speculativeDecoding,
      treeBudget: activeRuntimeProfile.treeBudget,
      vision: activeRuntimeProfile.vision,
      nextTab: "chat",
    });
  }

  function handleCopyMessage(text: string) {
    void navigator.clipboard.writeText(text).catch(() => {});
  }

  function handleDeleteMessage(index: number) {
    if (!activeChat) return;
    const sessionId = activeChat.id;
    const updatedMessages = activeChat.messages.filter((_, i) => i !== index);
    setWorkspace((current) => ({
      ...current,
      chatSessions: current.chatSessions.map((s) =>
        s.id === sessionId ? { ...s, messages: updatedMessages } : s,
      ),
    }));
    void updateSession(sessionId, { messages: updatedMessages })
      .then((session) => {
        setWorkspace((current) => ({
          ...current,
          chatSessions: upsertSession(current.chatSessions, session),
        }));
      })
      .catch(() => {});
  }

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
        modelRef: warm.ref,
        modelName: warm.name,
        backend: warm.engine,
        maxTokens: launchSettings.maxTokens,
        temperature: launchSettings.temperature,
      });
      setWorkspace((current) => ({
        ...current,
        chatSessions: upsertSession(current.chatSessions, updated),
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
      const updated = await delveMessage(activeChat.id, messageIndex);
      setWorkspace((current) => ({
        ...current,
        chatSessions: upsertSession(current.chatSessions, updated),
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
      const fork = await forkChatSession(activeChat.id, index);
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

  async function handleRetryMessage(index: number) {
    if (!activeChat) return;
    const messages = activeChat.messages;
    const target = messages[index];
    if (!target || target.role !== "assistant") return;

    let userIdx = index - 1;
    while (userIdx >= 0 && messages[userIdx].role !== "user") userIdx--;
    if (userIdx < 0) return;
    const userText = messages[userIdx].text;

    // Remove the user message + assistant response, then re-send.
    // Pass the text directly to sendMessage to avoid state-timing races.
    setWorkspace((current) => ({
      ...current,
      chatSessions: current.chatSessions.map((s) =>
        s.id === activeChat.id ? { ...s, messages: s.messages.slice(0, userIdx) } : s,
      ),
    }));
    await sendMessage(userText);
  }

  const DOC_EXTENSIONS = new Set([
    "pdf", "txt", "md", "rst", "csv", "json", "yaml", "yml", "toml",
    "py", "js", "ts", "tsx", "jsx", "rs", "go", "java", "c", "cpp",
    "h", "hpp", "rb", "php", "swift", "kt", "html", "css", "sh",
  ]);

  async function handleChatFileDrop(files: FileList) {
    if (!files?.length || !activeChat) return;
    for (const file of Array.from(files)) {
      if (isChatSong(file.name)) {
        if (!studioTools) {
          setError(`Switch Studio tools on to attach a song (${file.name})`);
          continue;
        }
        try {
          const { handle } = await uploadStoryboardMedia(file);
          const line = songReference(file.name, handle);
          setDraftMessage((draft) => (draft.trim() ? `${draft.trimEnd()}\n${line}` : line));
        } catch (err) {
          setError(err instanceof Error ? err.message : "Upload failed");
        }
      } else if (file.type.startsWith("image/")) {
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
  async function loadForTurn(payload: Parameters<typeof handleLoadModel>[0]) {
    turnLoadRef.current = { loading: true, stopped: false };
    const result = await handleLoadModel(payload);
    const { stopped } = turnLoadRef.current;
    turnLoadRef.current = { loading: false, stopped: false };
    if (!stopped) return result;
    setError(null);
    return { ...result, ok: false };
  }

  async function sendMessage(overrideText?: string, options: SendMessageOptions = {}) {
    const rawPrompt = overrideText ?? draftMessage;
    const trimmed = rawPrompt.trim();
    if (!trimmed) return;

    const sendingSessionId = activeChat?.id ?? null;
    const threadModel = sessionModelPayload(activeChat);
    const pendingImagesSnapshot = pendingImages.length > 0 ? [...pendingImages] : [];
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

    // The turn never started (its model did not load): the message goes back to the composer.
    const takeBackTurn = () => {
      if (optimisticTurnAdded && sendingSessionId) rollbackOptimisticTurnLocal(sendingSessionId, trimmed);
      restoreComposer();
    };

    const restoreComposer = () => {
      if (overrideText == null) {
        setDraftMessage(rawPrompt);
      }
      setPendingImages(pendingImagesSnapshot);
    };

    setDraftMessage("");
    setPendingImages([]);
    setChatBusySessionId(sendingSessionId);
    setError(null);

    if (optimisticTurnAdded && sendingSessionId) {
      appendOptimisticTurnLocal(sendingSessionId, trimmed);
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
      if (optimisticTurnAdded && sendingSessionId) {
        replaceOptimisticAssistantLocal(sendingSessionId, trimmed, offlineMessage);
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
      setDraftMessage("");
      setChatBusySessionId(null);
      return;
    }

    try {
      let sessionId = activeChat?.id;
      const needsProfileReload = threadModelAlreadyLoaded && !activeRuntimeProfileMatchesLaunchSettings;

      if (shouldLoadThreadModel && threadModel) {
        const loadResult = await loadForTurn({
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
        const loadResult = await loadForTurn({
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
        setChatBusySessionId(session.id);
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
        studioTools: studioTools || undefined,
        studioAutoApprove: studioTools && readStudioAutoApprove(sessionId ?? sendingSessionId) ? true : undefined,
        skills: readChatSkillsEnabled(sessionId ?? sendingSessionId) || undefined,
      };

      const streamingChatId = sessionId ?? sendingSessionId;
      if (streamingChatId && (!optimisticTurnAdded || streamingChatId !== sendingSessionId)) {
        appendOptimisticTurnLocal(streamingChatId, trimmed);
      }

      const streamAbort = new AbortController();
      streamAbortRef.current = streamAbort;
      streamStarted = true;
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

          // Phase 2.0.5-A: stuck prompt-eval watchdog. Arm a timer when the
          // backend announces prompt_eval. If the timer fires before the
          // generating phase begins (60s), cancel the generation — the
          // model is almost certainly hung on prefill.
          if (phase === "prompt_eval") {
            if (promptEvalTimeoutRef.current) {
              clearTimeout(promptEvalTimeoutRef.current);
              promptEvalTimeoutRef.current = null;
            }
            const timeoutMs = promptEvalTimeoutMs(streamPayload);
            if (timeoutMs !== null) promptEvalTimeoutRef.current = setTimeout(() => {
              promptEvalTimeoutRef.current = null;
              setError(
                "Prompt processing exceeded 60 seconds without producing a token. " +
                "The model may be stuck on prefill (large context, OOM, or thermal throttle). " +
                "Cancelling — try again with a shorter prompt or a smaller model.",
              );
              void cancelChatGeneration(streamingChatId).catch(() => {
                // backend may already be done; client abort below still applies
              });
              if (streamAbortRef.current) {
                streamAbortRef.current.abort();
                streamAbortRef.current = null;
              }
              setChatBusySessionId(null);
            }, timeoutMs);
          } else if (phase === "generating") {
            if (promptEvalTimeoutRef.current) {
              clearTimeout(promptEvalTimeoutRef.current);
              promptEvalTimeoutRef.current = null;
            }
          }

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
          // Phase 2.0.5-A: clear the prompt-eval watchdog when generation
          // completes naturally so a stale timer can't abort a follow-up turn.
          if (promptEvalTimeoutRef.current) {
            clearTimeout(promptEvalTimeoutRef.current);
            promptEvalTimeoutRef.current = null;
          }
          // Phase 2.12: clear the one-turn override now that this turn
          // has finished — next plain message reverts to the session
          // default. Preserves "one-turn" semantics.
          setOneTurnOverride(null);
          setWorkspace((current) =>
            syncRuntime(
              { ...current, chatSessions: upsertSession(current.chatSessions, response.session) },
              response.runtime,
            ),
          );
          setActiveChatId(response.session.id);
        },
        // Stopped by the user (the Stop button, or the backend saying so): not an error. A reply that had
        // not produced any text yet leaves no empty bubble behind.
        onCancelled: () => {
          if (promptEvalTimeoutRef.current) {
            clearTimeout(promptEvalTimeoutRef.current);
            promptEvalTimeoutRef.current = null;
          }
          if (streamingChatId) {
            setWorkspace((current) => ({
              ...current,
              chatSessions: current.chatSessions.map((s) => {
                if (s.id !== streamingChatId) return s;
                const last = s.messages[s.messages.length - 1];
                const empty = last?.role === "assistant" && !last.text && !last.reasoning && !(last.toolCalls?.length);
                return empty ? { ...s, messages: s.messages.slice(0, -1) } : s;
              }),
            }));
          }
        },
        onError: (errMsg) => {
          if (promptEvalTimeoutRef.current) {
            clearTimeout(promptEvalTimeoutRef.current);
            promptEvalTimeoutRef.current = null;
          }
          setError(chatErrorText(errMsg));
          if (streamingChatId) {
            setWorkspace((current) => ({
              ...current,
              chatSessions: current.chatSessions.map((s) => {
                if (s.id !== streamingChatId) return s;
                let msgs = [...s.messages];
                // Remove the empty assistant placeholder, but keep the user message
                if (msgs.length > 0 && msgs[msgs.length - 1].role === "assistant" && !msgs[msgs.length - 1].text) {
                  msgs = msgs.slice(0, -1);
                }
                return { ...s, messages: msgs };
              }),
            }));
          }
        },
      }, streamAbort);
    } catch (actionError) {
      // Aborted by user — not a real error
      if (actionError instanceof DOMException && actionError.name === "AbortError") {
        if (!streamStarted && sendingSessionId && optimisticTurnAdded) {
          rollbackOptimisticTurnLocal(sendingSessionId, trimmed);
        }
        setChatBusySessionId(null);
        streamAbortRef.current = null;
        return;
      }
      if (!streamStarted) {
        if (sendingSessionId && optimisticTurnAdded) {
          rollbackOptimisticTurnLocal(sendingSessionId, trimmed);
        }
        restoreComposer();
      }
      const detail = actionError instanceof Error ? actionError.message : "Unknown error";
      if (detail.includes("Load a model") || detail.includes("409")) {
        setError("No model is loaded. Select a model and try again.");
      } else {
        setError(chatErrorText(detail));
      }
      if (sendingSessionId) {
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
      setChatBusySessionId(null);
      streamAbortRef.current = null;
    }
  }

  function cancelGeneration() {
    // Phase 2.0.5-A: clear watchdog so the manual cancel path doesn't race
    // with the timeout firing.
    if (promptEvalTimeoutRef.current) {
      clearTimeout(promptEvalTimeoutRef.current);
      promptEvalTimeoutRef.current = null;
    }
    // First, ask the backend to flip the cancel flag for the active session
    // so the streaming loop stops generating tokens. Then abort the local
    // fetch so the client stops decoding remaining buffered output.
    const activeSessionId = busySessionId;
    if (activeSessionId) {
      void cancelChatGeneration(activeSessionId).catch(() => {
        // Backend may already be done or unreachable; client-side abort still applies
      });
    }
    if (streamAbortRef.current) {
      streamAbortRef.current.abort();
      streamAbortRef.current = null;
    }
    if (turnLoadRef.current.loading) {
      turnLoadRef.current.stopped = true;
      void cancelModelLoad().catch(() => {
        // The load's own answer says what happened
      });
    }
    setChatBusySessionId(null);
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
    studioTools,
    setStudioTools,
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
