import { afterEach, describe, expect, it } from "vitest";
import type { ChatSession, LoadedModel, ModelVariant } from "../../types";
import { answer, api, closeChatPage, loaded, openChatPage, question, replies, thread, type Given } from "./chatPage";

// What a chat message asks of the backend: the model it loads first, and the request of its reply (FE-8).
afterEach(closeChatPage);

const MODEL = {
  modelRef: "org/model-a", modelName: "Model A", canonicalRepo: "org/model-a-repo", source: "library", path: "/models/a", backend: "mlx",
};
const PROFILE = {
  cacheBits: 0, fp16Layers: 4, fusedAttention: false, cacheStrategy: "native", fitModelInMemory: true, contextTokens: 32768,
  speculativeDecoding: false, treeBudget: 0, vision: false,
};
const PLAIN = {
  sessionId: "c1", title: "Thread c1", prompt: "Hello", messageId: expect.stringMatching(/^[0-9a-z]+-[0-9a-z]+$/),
  ...MODEL, ...PROFILE, thinkingMode: "off", temperature: 0.7, maxTokens: 4096,
};
const other = { ref: "org/model-b", name: "Model B", engine: "llama.cpp", warm: true, active: false };
/** A model loaded with other settings than the launch settings `given`. */
const withProfile = (more: Partial<LoadedModel>): LoadedModel => ({ ...loaded, ...more });
type Page = Awaited<ReturnType<typeof openChatPage>>;

describe("the request of a reply", () => {
  it("names the chat, the message, the model and the launch settings, and nothing that is off", async () => {
    const page = await openChatPage();
    await page.send("  Hello \n");
    expect(replies.map((reply) => reply.asked)).toEqual([PLAIN]);
    expect(page.load).not.toHaveBeenCalled();
  });

  const settings: [string, Given, (page: Page) => Promise<unknown> | void, Record<string, unknown>][] = [
    ["a new name for the chat", {}, (page) => page.act((chat) => chat.setThreadTitleDraft("  Boats ")), { title: "Boats" }],
    ["pictures", {}, (page) => page.act((chat) => chat.setPendingImages(["aGk="])), { images: ["aGk="] }],
    ["tools", {}, (page) => page.act((chat) => chat.setEnableTools(true)), { enableTools: true }],
    ["skills", { kept: { "chaosengine.chat.skills.c1": "1" } }, () => undefined, { skills: true }],
    ["a temperature of its own", { kept: { "chat.tempOverride.c1": "0" } }, () => undefined, { temperature: 0 }],
    ["the launch temperature and length", { launch: { temperature: 1.1, maxTokens: 99 } }, () => undefined, { temperature: 1.1, maxTokens: 99 }],
    ["samplers", { kept: { "chat.samplers.c1": '{"topP":0.9,"seed":7,"jsonSchemaText":"{\\"type\\":\\"object\\"}"}' } }, () => undefined,
      { topP: 0.9, seed: 7, jsonSchema: { type: "object" } }],
    ["another cache", { kept: { "chat.kvStrategy.c1": '{"strategy":"turboquant","bits":4}' } }, () => undefined,
      { cacheStrategy: "turboquant", cacheBits: 4 }],
    ["token chances", { settings: { advancedLogprobs: true } }, () => undefined, { logprobs: 5 }],
    ["an effort without thinking", { kept: { "chat.reasoningEffort.c1": "high" } }, () => undefined, {}],
    ["thinking", { chats: [thread("c1", { thinkingMode: "auto" })] }, () => undefined, { thinkingMode: "auto" }],
    ["thinking with an effort", { chats: [thread("c1", { thinkingMode: "auto" })], kept: { "chat.reasoningEffort.c1": "high" } }, () => undefined,
      { thinkingMode: "auto", reasoningEffort: "high" }],
    ["launch settings", {
      launch: { cacheBits: 2, fp16Layers: 6, fusedAttention: true, cacheStrategy: "turboquant", fitModelInMemory: false, contextTokens: 1000, speculativeDecoding: true, treeBudget: 8, vision: true },
      model: withProfile({ cacheBits: 2, fp16Layers: 6, fusedAttention: true, cacheStrategy: "turboquant", fitModelInMemory: false, contextTokens: 1000, speculativeDecoding: true, treeBudget: 8 }),
    }, () => undefined,
    { cacheBits: 2, fp16Layers: 6, fusedAttention: true, cacheStrategy: "turboquant", fitModelInMemory: false, contextTokens: 1000, speculativeDecoding: true, treeBudget: 8, vision: true }],
    ["another model for one message", {}, (page) => page.act((chat) => chat.setOneTurnOverride(other)), {
      modelRef: "org/model-b", modelName: "Model B", backend: "llama.cpp", oneTurnOverride: true,
      canonicalRepo: undefined, source: undefined, path: undefined,
    }],
    ["the chat's own model for one message", {}, (page) => page.act((chat) => chat.setOneTurnOverride({ ...other, ref: loaded.ref })), {}],
  ];
  it.each(settings)("with %s", async (_what, given, set, expected) => {
    const page = await openChatPage(given);
    await set(page);
    await page.send("Hello");
    expect(page.load).not.toHaveBeenCalled();
    expect(replies[0].asked).toEqual({ ...PLAIN, ...expected });
  });

  it("from a voice call speaks in short sentences and does not think", async () => {
    const page = await openChatPage({ chats: [thread("c1", { thinkingMode: "auto" })], kept: { "chat.reasoningEffort.c1": "high" } });
    await page.send("Hello", { voice: true });
    expect(replies[0].asked).toEqual({ ...PLAIN, voiceTurn: true, systemPrompt: expect.stringContaining("read aloud") });
  });

  it("asked once more names what it replaces, and takes nothing from the composer", async () => {
    const page = await openChatPage();
    await page.act((chat) => { chat.setPendingImages(["aGk="]); chat.setDraftMessage("Half a thought"); });
    await page.act((chat) => chat.handleRetryMessage(1));
    expect(replies[0].asked).toEqual({ ...PLAIN, prompt: question.text, replaces: ["q1", "q1-reply"] });
    expect([page.chat.pendingImages, page.chat.draftMessage.get()]).toEqual([["aGk="], "Half a thought"]);
  });

  it("asked once more does not name a message that the backend never got", async () => {
    const messages = [question, answer, { role: "user" as const, text: "Lost", metrics: null }];
    const page = await openChatPage({ chats: [thread("c1", { messages })] });
    await page.act((chat) => chat.handleRetryMessage(1));
    expect(replies[0].asked.replaces).toEqual(["q1", "q1-reply"]);
  });

  it("without a chat goes to the one the backend makes", async () => {
    api.createSession.mockResolvedValue(thread("made", { title: "New chat", messages: [], modelRef: null }));
    const page = await openChatPage({ chats: [] });
    await page.send("Hello");
    expect(api.createSession).toHaveBeenCalledWith("New chat");
    expect(replies[0].asked).toEqual({ ...PLAIN, sessionId: "made", title: undefined });
    expect(page.chat.activeChatId).toBe("made");
    expect(page.messages("made")?.map((message) => message.text)).toEqual(["Hello", ""]);
  });
});

describe("the model a message needs", () => {
  const variant = { id: "org/first", name: "First", repo: "org/first-repo", backend: "llama.cpp" } as ModelVariant;
  const needs = async (given: Given) => {
    const page = await openChatPage(given);
    await page.send("Hello");
    expect(replies).toHaveLength(1);
    return page.load.mock.calls.map(([payload]) => JSON.parse(JSON.stringify(payload)) as unknown);
  };

  it("is loaded with the launch settings when none is, or another one", async () => {
    expect(await needs({ model: null, launch: { contextTokens: 1000, vision: true } }))
      .toEqual([{ ...MODEL, ...PROFILE, contextTokens: 1000, vision: true }]);
    await closeChatPage();
    expect(await needs({ model: { ...loaded, ref: "org/model-b", canonicalRepo: null, path: "/models/b" } })).toEqual([{ ...MODEL, ...PROFILE }]);
  });

  it("is loaded again, and says so, when the launch settings changed", async () => {
    expect(await needs({ launch: { contextTokens: 1000 } }))
      .toEqual([{ ...MODEL, ...PROFILE, contextTokens: 1000, busyLabel: "Reloading model for updated launch settings..." }]);
  });

  it.each<[string, Partial<ChatSession>]>([
    ["its name", { canonicalRepo: null, modelPath: null }],
    ["its repository", { modelRef: "another name", modelPath: null }],
    ["its folder", { modelRef: "another name", canonicalRepo: null }],
  ])("is not loaded again when %s is the loaded one's", async (_what, more) => {
    expect(await needs({ chats: [thread("c1", more)] })).toEqual([]);
  });

  it("is not loaded again when the engine was given the chat's folder under another name", async () => {
    const path = thread("c1", {}).modelPath;
    expect(await needs({ model: { ...loaded, ref: "another name", canonicalRepo: null, path: null, runtimeTarget: path } })).toEqual([]);
  });

  it("comes from the catalogue, on the engine that fits, for a chat that does not say", async () => {
    const chats = [thread("c1", { modelSource: null, modelBackend: null })];
    expect(await needs({ chats, model: null })).toEqual([{ ...MODEL, ...PROFILE, source: "catalog", backend: "auto" }]);
  });

  it("is the loaded one for a chat without a model, and else the first of the catalogue", async () => {
    const chats = [thread("c1", { modelRef: null })];
    expect(await needs({ chats, firstModel: variant })).toEqual([]);
    expect(replies[0].asked).toEqual(PLAIN);
    await closeChatPage();
    const first = { modelRef: "org/first", modelName: "First", canonicalRepo: "org/first-repo", source: "catalog", backend: "llama.cpp" };
    expect(await needs({ chats, model: null, firstModel: variant })).toEqual([{ ...first, ...PROFILE }]);
    expect(replies[0].asked).toEqual({ ...PLAIN, ...first, path: undefined });
  });

  it("that stopped by itself is loaded again from its notice, and Chat stays open", async () => {
    const page = await openChatPage({ model: null });
    await page.act((chat) => chat.handleLoadStoppedModel());
    expect(page.load.mock.calls).toEqual([[{ ...MODEL, ...PROFILE, nextTab: "chat" }]]);
  });
});
