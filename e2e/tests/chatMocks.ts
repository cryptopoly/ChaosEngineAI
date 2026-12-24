import type { Page, Route } from "@playwright/test";

// Shared Chat mocks (UX declutter phase 5): a loaded chat model, a saved thread and a small library are added to
// the real workspace answer, so the composer, its Settings popover, the model details and the Select Model dialog
// can be checked without loading anything. `host: "mac"` says Apple Silicon with MLX models and the Mac-only
// launch settings (MLX cache strategies, DFlash).

export const CHAT_MODEL = "Mock Chat 8B";

// Where the library scan finds a repo-named model: a Hugging Face cache folder, which names its repo. The app
// matches such an item to a catalogue row only by that repo (a folder elsewhere gets a looser word match, which on a
// Mac backend's catalogue tied "Mock-Chat-8B-4bit" to an MLX row it is not).
const libraryPath = (name: string) => `/mock/hub/models--${name.replace("/", "--")}`;

const item = (name: string, format: string, backend: string, quantization: string, sizeGb: number, maxContext: number) => ({
  name,
  path: libraryPath(name),
  format,
  sourceKind: "HF cache",
  quantization,
  backend,
  modelType: "text",
  sizeGb,
  loadSizeGb: null,
  lastModified: "2026-12-01 10:00",
  actions: ["Run Chat", "Run Server", "Cache Preview", "Delete"],
  directoryId: "models",
  directoryLabel: "Models folder",
  directoryPath: "/mock/hub",
  maxContext,
  mtpHeads: false,
  broken: false,
  brokenReason: null,
});

export const PC_LIBRARY = [
  item("mock/chat-8b-GGUF", "GGUF", "llama.cpp", "Q4_K_M", 4.9, 32768),
  item("mock/coder-14b-GGUF", "GGUF", "llama.cpp", "Q4_K_M", 8.7, 131072),
  item("mock/tiny-2b-GGUF", "GGUF", "llama.cpp", "Q8_0", 2.1, 8192),
  item("mock/reasoner-30b-GGUF", "GGUF", "llama.cpp", "Q4_K_M", 19.1, 262144),
];

export const MAC_LIBRARY = [
  item("mlx-community/Mock-Chat-8B-4bit", "MLX", "mlx", "4-bit", 4.6, 32768),
  item("mlx-community/Mock-Coder-14B-4bit", "MLX", "mlx", "4-bit", 8.2, 131072),
  item("mock/tiny-2b-GGUF", "GGUF", "llama.cpp", "Q8_0", 2.1, 8192),
];

const MAC_STRATEGIES = [
  { id: "native", name: "Native f16", available: true, bitRange: null, defaultBits: null, supportsFp16Layers: false, availabilityBadge: "Ready", availabilityTone: "success", appliesTo: ["text"] },
  { id: "turboquant", name: "TurboQuant", available: true, bitRange: [1, 2, 3, 4], defaultBits: 3, supportsFp16Layers: true, availabilityBadge: "Ready", availabilityTone: "success", appliesTo: ["text"] },
  { id: "triattention", name: "TriAttention", available: false, bitRange: null, defaultBits: null, supportsFp16Layers: false, availabilityBadge: "Install", availabilityTone: "warning", availabilityReason: "Not installed", appliesTo: ["text"] },
];

const DEFAULT_CAPABILITIES = { supportsTools: true, supportsVision: true, supportsReasoning: true };

export function loadedModel(host: "pc" | "mac", capabilities: Record<string, boolean> = DEFAULT_CAPABILITIES) {
  const ref = host === "mac" ? MAC_LIBRARY[0].name : PC_LIBRARY[0].name;
  const engine = host === "mac" ? "mlx" : "llama.cpp";
  const modelPath = libraryPath(ref);
  return {
    state: "loaded",
    loadedModel: {
      ref, name: CHAT_MODEL, canonicalRepo: ref, backend: engine, source: "library", engine,
      cacheStrategy: "native", cacheBits: 0, fp16Layers: 0, fusedAttention: false, fitModelInMemory: true,
      contextTokens: 8192, loadedAt: "2026-12-05 10:00:00", path: modelPath, runtimeTarget: modelPath,
      speculativeDecoding: false, treeBudget: 0, capabilities,
    },
  };
}

export function savedThread(host: "pc" | "mac", over: Record<string, unknown> = {}) {
  const ref = host === "mac" ? MAC_LIBRARY[0].name : PC_LIBRARY[0].name;
  return {
    id: "session-phase5", title: "Trip plan for the harbour shoot", updatedAt: "2026-12-05 10:00:00", pinned: false,
    model: CHAT_MODEL, modelRef: ref, canonicalRepo: ref, modelSource: "library", modelBackend: host === "mac" ? "mlx" : "llama.cpp",
    thinkingMode: "off", cacheLabel: "Native f16", cacheStrategy: "native", cacheBits: 0, fp16Layers: 0, fusedAttention: false,
    fitModelInMemory: true, contextTokens: 8192, speculativeDecoding: false, dflashDraftModel: null, treeBudget: 0,
    messages: [
      { id: "m0", role: "user", text: "Plan a two-day shoot at the harbour. Keep it short.", metrics: null },
      { id: "m1", role: "assistant", text: "**Day 1**\n\n- Dawn: wide shots from the pier\n- Noon: interviews in the net loft\n\n**Day 2**\n\n- Boats returning at nine\n- Pick-ups and sound", metrics: null },
    ],
    ...over,
  };
}

export interface ChatWorld {
  host?: "pc" | "mac";
  /** false: nothing is loaded (the thread still names its model). */
  loaded?: boolean;
  /** false: no saved thread. */
  thread?: boolean;
  capabilities?: Record<string, boolean>;
  warmModels?: Array<{ ref: string; name: string; engine: string }>;
  threadOverrides?: Record<string, unknown>;
  otherThreads?: Array<Record<string, unknown>>;
  /** The launch settings are what the model was loaded with. Otherwise a sent message loads it again first, and then
   * waits for the real backend's whole workspace. */
  sameSettings?: boolean;
  /** The backend says that the chats cannot be written to the disk. */
  chatsNotSaved?: boolean;
}

export async function mockChat(page: Page, world: ChatWorld = {}): Promise<void> {
  const host = world.host ?? "pc";
  let runtime: Record<string, unknown> = {};
  await page.route("**/api/workspace", async (route: Route) => {
    const response = await route.fetch();
    const body = await response.json();
    body.library = host === "mac" ? MAC_LIBRARY : PC_LIBRARY;
    body.libraryStatus = "ready";
    body.system = host === "mac"
      ? {
          ...body.system, platform: "Darwin", arch: "arm64", gpuVramTotalGb: null, totalMemoryGb: 64, availableMemoryGb: 40,
          mlxAvailable: true, mlxLmAvailable: true, availableCacheStrategies: MAC_STRATEGIES,
          dflash: { available: true, mlxAvailable: true, vllmAvailable: false, ddtreeAvailable: true, supportedModels: [MAC_LIBRARY[0].name] },
        }
      : { ...body.system, platform: "Windows", arch: "x86_64", gpuVramTotalGb: 24 };
    if (world.loaded !== false) body.runtime = { ...body.runtime, ...loadedModel(host, world.capabilities) };
    if (world.warmModels) body.runtime.warmModels = world.warmModels;
    if (world.sameSettings) body.settings.launchPreferences = { ...body.settings.launchPreferences, contextTokens: 8192 };
    body.chatSessions = [...(world.thread === false ? [] : [savedThread(host, world.threadOverrides)]), ...(world.otherThreads ?? [])];
    if (world.chatsNotSaved !== undefined) body.chatsNotSaved = world.chatsNotSaved;
    runtime = body.runtime;
    await route.fulfill({ response, json: body });
  });
  await page.route("**/api/models/load", (route) => route.fulfill({ json: { runtime } }));
}

/** Script the chat stream; each sent message opens a new one. ``refuse``: at once, or when ``__refuse`` is called. */
export async function scriptStream(page: Page, refuse: boolean | "later" = false) {
  await page.addInitScript((refused) => {
    const original = window.fetch.bind(window);
    const encoder = new TextEncoder();
    const w = window as unknown as Record<string, unknown>;
    w.__sent = [];
    const streams: Array<(events: unknown[], close: boolean) => void> = [];
    w.__push = (events: unknown[], close: boolean, stream: number) => streams.at(stream)?.(events, close);
    window.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      if (!url.includes("/api/chat/generate/stream")) return original(input, init);
      (w.__sent as unknown[]).push(JSON.parse(String(init?.body)));
      const refusal = () => new Response(JSON.stringify({ detail: "A render is using the graphics memory." }), { status: 409 });
      if (refused === "later") return new Promise((resolve) => { w.__refuse = () => resolve(refusal()); });
      if (refused) return Promise.resolve(refusal());
      let controller: ReadableStreamDefaultController<Uint8Array>;
      const body = new ReadableStream<Uint8Array>({ start: (c) => { controller = c; } });
      init?.signal?.addEventListener("abort", () => controller.error(new DOMException("aborted", "AbortError")));
      streams.push((events, close) => {
        for (const event of events) controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`));
        if (close) controller.close();
      });
      return Promise.resolve(new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } }));
    };
  }, refuse);
}

/** ``stream``: which reply, the newest one by default. */
export const push = (page: Page, events: unknown[], close = false, stream = -1) =>
  page.evaluate(([list, end, n]) => (window as unknown as { __push: (e: unknown[], c: boolean, n: number) => void })
    .__push(list as unknown[], end as boolean, n as number), [events, close, stream] as const);
export const sentBodies = (page: Page) => page.evaluate(() => (window as unknown as { __sent: Array<{ prompt: string; replaces?: string[]; messageId?: string }> }).__sent);
