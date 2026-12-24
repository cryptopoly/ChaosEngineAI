/**
 * The chat hook on a page of its own, with a stand-in for the backend: a test says what the reply's stream brings, and
 * in which order. Import this before anything that loads `../useChat`, and call `closeChatPage()` after each test.
 */
import { useState, type SetStateAction } from "react";
import { vi } from "vitest";
import type { StreamCallbacks } from "../../api";
import { emptyLaunchPreferences, emptyWorkspace } from "../../defaults";
import type { ChatMessage, ChatSession, GeneratePayload, LaunchPreferences, LoadedModel, ModelVariant, WorkspaceData } from "../../types";
import { pass, renderHook, stubPage, type RenderedHook } from "./renderHook";

vi.mock("../../api", async (original) => ({
  ...(await original<Record<string, unknown>>()),
  ...Object.fromEntries([
    "addMessageVariant", "cancelChatGeneration", "cancelModelLoad", "checkBackend", "createSession", "deleteSession",
    "delveMessage", "fetchStudioTurn", "forkChatSession", "generateChatStream", "getChat", "getTauriBackendInfo",
    "restartManagedBackend", "updateSession", "uploadSessionDocument",
  ].map((name) => [name, vi.fn()])),
}));
vi.mock("../../utils/appConfirm", () => ({ appConfirm: vi.fn(async () => true) }));

export const api = vi.mocked(await import("../../api"));
const { useChat } = await import("../useChat");

// Loaded here and not inside the first test, whose time a busy computer could use up.
stubPage();
await import("react-dom/client");
await import("react-dom/test-utils");
vi.unstubAllGlobals();

export const launch: LaunchPreferences = { ...emptyLaunchPreferences };

export const loaded: LoadedModel = {
  ref: "org/model-a", name: "Model A", canonicalRepo: "org/model-a-repo", backend: "mlx", source: "library", engine: "mlx",
  cacheBits: launch.cacheBits, fp16Layers: launch.fp16Layers, fusedAttention: launch.fusedAttention,
  cacheStrategy: launch.cacheStrategy, fitModelInMemory: launch.fitModelInMemory, contextTokens: launch.contextTokens,
  loadedAt: "", path: "/models/a", runtimeNote: null, speculativeDecoding: false, treeBudget: 0,
};

export const question: ChatMessage = { id: "q1", role: "user", text: "First question", metrics: null };
export const answer: ChatMessage = { id: "q1-reply", role: "assistant", text: "First answer", metrics: null };

/** A saved chat that uses the loaded model. */
export function thread(id: string, more: Partial<ChatSession> = {}): ChatSession {
  return {
    id, title: `Thread ${id}`, updatedAt: "", model: loaded.name, modelRef: loaded.ref, canonicalRepo: loaded.canonicalRepo,
    modelSource: loaded.source, modelPath: loaded.path, modelBackend: loaded.backend, thinkingMode: "off", cacheLabel: "Native f16",
    messages: [question, answer], ...more,
  };
}

interface Reply {
  /** The request as it goes over the wire. */
  asked: GeneratePayload & Record<string, unknown>;
  say: StreamCallbacks;
  /** The stream closes. */
  close: () => void;
}
export const replies: Reply[] = [];

function startReply(payload: GeneratePayload, callbacks: StreamCallbacks, controller?: AbortController): Promise<void> {
  return new Promise((close) => {
    let ended = false; // once a reply said how it ended, the end of its stream says nothing more
    const say: StreamCallbacks = {
      ...callbacks,
      onDone: (response) => { ended = true; callbacks.onDone(response); },
      onError: (...why) => { ended = true; callbacks.onError(...why); },
      onCancelled: () => { ended = true; callbacks.onCancelled?.(); },
    };
    controller?.signal.addEventListener("abort", () => {
      if (!ended) say.onCancelled?.();
      close();
    });
    replies.push({ asked: JSON.parse(JSON.stringify(payload)), say, close });
  });
}

export interface Given {
  chats?: ChatSession[];
  model?: LoadedModel | null;
  launch?: Partial<LaunchPreferences>;
  settings?: Partial<WorkspaceData["settings"]>;
  online?: boolean;
  /** Answers for a model load. */
  load?: (payload: unknown) => Promise<{ ok: boolean }>;
  firstModel?: ModelVariant;
  /** What this browser keeps. */
  kept?: Record<string, string>;
}

let hook: RenderedHook<{ chat: ReturnType<typeof useChat>; workspace: WorkspaceData; error: string | null }> | null = null;

export async function openChatPage(given: Given = {}) {
  vi.useFakeTimers();
  stubPage();
  Object.assign(window, { localStorage: { getItem: (key: string) => given.kept?.[key] ?? null } });
  replies.length = 0;
  api.generateChatStream.mockImplementation(startReply);
  api.cancelChatGeneration.mockResolvedValue({ sessionId: "", cancelled: true, wasActive: true });
  api.fetchStudioTurn.mockResolvedValue({ sessionId: "", running: false, plans: [] });
  const load = vi.fn(given.load ?? (async () => ({ ok: true })));
  const refresh = vi.fn(async () => undefined);
  const endLoad = vi.fn((send: () => Promise<unknown>) => send());
  const model = given.model === undefined ? loaded : given.model;
  const start: WorkspaceData = {
    ...emptyWorkspace,
    settings: { ...emptyWorkspace.settings, ...given.settings },
    runtime: { ...emptyWorkspace.runtime, loadedModel: model },
    chatSessions: given.chats ?? [thread("c1"), thread("c2")],
  };
  let changes = 0;
  const page = await renderHook(() => {
    const [workspace, change] = useState(start);
    const [setWorkspace] = useState(() => (next: SetStateAction<WorkspaceData>) => {
      changes += 1;
      change(next);
    });
    const [online, setOnline] = useState(given.online ?? true);
    const [error, showError] = useState<string | null>(null);
    const setError = (msg: string | null, only?: string) =>
      showError((shown) => (only === undefined || shown === only ? msg : shown));
    const chat = useChat(
      workspace, setWorkspace, online, setOnline, setError, { ...launch, ...given.launch }, load, given.firstModel ?? null,
      "Launch label", "Loaded label", refresh, endLoad,
    );
    return { chat, workspace, error };
  });
  hook = page;
  const act = (what: (chat: ReturnType<typeof useChat>) => unknown) => pass(0, () => void what(page.now.chat));
  return {
    load, refresh, endLoad, act,
    get chat() { return page.now.chat; },
    get error() { return page.now.error; },
    get workspace() { return page.now.workspace; },
    /** How often the workspace was set. */
    get changes() { return changes; },
    messages: (id = "c1") => page.now.workspace.chatSessions.find((chat) => chat.id === id)?.messages,
    /** The last message of a chat: the reply that is written. */
    reply: (id = "c1") => page.now.workspace.chatSessions.find((chat) => chat.id === id)?.messages.slice(-1)[0],
    send: (text?: string, options?: Parameters<ReturnType<typeof useChat>["sendMessage"]>[1]) => act((chat) => chat.sendMessage(text, options)),
    /** The stream of the newest reply (or the one at ``at``) brings this. */
    brings: (what: (say: Required<StreamCallbacks>) => void, at = replies.length - 1) => pass(0, () => what(replies[at].say as Required<StreamCallbacks>)),
  };
}

export async function closeChatPage(): Promise<void> {
  await hook?.close();
  hook = null;
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.clearAllMocks();
}
