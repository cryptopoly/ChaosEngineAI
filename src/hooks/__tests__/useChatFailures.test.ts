import i18next from "i18next";
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { answer, api, closeChatPage, loaded, openChatPage, question, replies, thread } from "./chatPage";
import { pass } from "./renderHook";

// What the page says and keeps when the backend cannot be reached, or does not do what was asked (FE-6, FE-8).
afterEach(closeChatPage);

const texts = (messages: { text: string }[] | undefined) => messages?.map((message) => message.text);
const NOT_REACHED = "The backend is not answering, so this message did not reach a model.";
const SEND_AGAIN = `${NOT_REACHED} Send it again when the notice at the top of the page has cleared.`;

describe("without a backend", () => {
  const offline = async (given: Parameters<typeof openChatPage>[0] = {}, startupError?: string) => {
    api.checkBackend.mockResolvedValue(false);
    api.getTauriBackendInfo.mockResolvedValue({ managedByTauri: false, startupError } as never);
    return openChatPage({ online: false, ...given });
  };

  it("the thread says why there is no reply, and that a message can be sent again", async () => {
    const page = await offline();
    await page.send("Hello");
    expect(replies).toHaveLength(0);
    expect(texts(page.messages())).toEqual(["First question", "First answer", "Hello", SEND_AGAIN]);
    expect(page.messages()?.slice(2).map((message) => message.id)).toEqual([undefined, undefined]);
    expect([page.error, page.chat.chatBusySessionId, page.chat.activeChatId]).toEqual([null, null, "c1"]);
  });

  it("a backend that did not start says what it said", async () => {
    const page = await offline({}, "port in use");
    await page.send("Hello");
    expect(page.reply()?.text).toBe(`${NOT_REACHED} It could not be restarted: port in use`);
    expect(page.error).toBe("API service restart failed: port in use");
  });

  it("a message without a chat is kept in one of this window, named by it", async () => {
    const page = await offline({ chats: [], launch: { contextTokens: 1000 } });
    vi.setSystemTime(new Date("2026-12-23T12:00:00Z"));
    await page.send("Tell me about boats");
    const id = `local-${Date.now()}`;
    expect(page.workspace.chatSessions).toEqual([{
      id, title: "Boats", updatedAt: expect.any(String), model: "Model A", modelRef: "org/model-a", canonicalRepo: "org/model-a-repo",
      modelSource: "library", modelPath: "/models/a", modelBackend: "mlx", thinkingMode: "off", cacheLabel: "Launch label",
      cacheStrategy: "native", cacheBits: 0, fp16Layers: 4, fusedAttention: false, fitModelInMemory: true, contextTokens: 1000,
      speculativeDecoding: false, dflashDraftModel: null, treeBudget: 0,
      messages: [{ role: "user", text: "Tell me about boats", metrics: null }, { role: "assistant", text: SEND_AGAIN, metrics: null }],
    }]);
    expect(page.chat.activeChatId).toBe(id);
  });

  it("and without a model, says to choose one in its place", async () => {
    const page = await offline({ chats: [], model: null });
    await page.send("Boats");
    expect(page.workspace.chatSessions[0]).toMatchObject({ model: "Choose a model", modelRef: null, modelSource: "catalog", modelPath: null, modelBackend: "auto" });
  });

  it.each([[undefined, SEND_AGAIN], ["port in use", "API service restart failed: port in use"]])(
    "a retry leaves the thread as it was and says why (%s)", async (startupError, says) => {
      const page = await offline({}, startupError);
      await page.act((chat) => chat.handleRetryMessage(1));
      expect(page.messages()).toEqual([question, answer]);
      expect(page.error).toBe(says);
    });

  it("one the app can restart is waited for, and then has the message", async () => {
    api.getTauriBackendInfo.mockResolvedValue({ managedByTauri: true } as never);
    api.restartManagedBackend.mockResolvedValue({ managedByTauri: true } as never);
    api.checkBackend.mockResolvedValueOnce(false).mockResolvedValueOnce(false).mockResolvedValue(true);
    const page = await openChatPage({ online: false });
    await page.send("Hello");
    expect(replies).toHaveLength(0);
    await pass(1000);
    expect(page.refresh).toHaveBeenCalledWith("c1");
    expect(replies).toHaveLength(1);
  });
});

describe("a message whose turn does not start", () => {
  it("is back in the composer when the model did not load; a retried reply is back in the thread", async () => {
    const page = await openChatPage({ model: null, load: async () => ({ ok: false }) });
    await page.act((chat) => chat.setDraftMessage("Hello"));
    await page.send();
    expect([replies.length, page.chat.draftMessage.get(), page.chat.chatBusySessionId]).toEqual([0, "Hello", null]);
    expect(page.messages()).toEqual([question, answer]);
    await page.act((chat) => chat.handleRetryMessage(1));
    expect(page.messages()).toEqual([question, answer]);
    expect(page.chat.draftMessage.get()).toBe("Hello");
  });

  it.each<[unknown, string]>([
    [new Error("disk full"), "Chat error: disk full"],
    ...["Failed to fetch", "Load failed", "NetworkError when attempting to fetch resource."].map((words): [unknown, string] => (
      [new Error(words), "The backend is not answering, so the message was not sent. Send it again when the app has reconnected."])),
    [new Error("Request failed with status 409"), "No model is loaded. Select a model and try again."],
    ["odd", "Chat error: Unknown error"],
  ])("is back in the composer when no chat could be made for it (%s)", async (why, says) => {
    api.createSession.mockRejectedValue(why);
    const page = await openChatPage({ chats: [] });
    await page.act((chat) => chat.setDraftMessage("Hello"));
    await page.send();
    expect([page.error, page.chat.draftMessage.get(), replies.length]).toEqual([says, "Hello", 0]);
  });
});

type Chat = Awaited<ReturnType<typeof openChatPage>>["chat"];
const asks: [string, keyof typeof api, (chat: Chat) => unknown, string][] = [
  ["a new name", "updateSession", (chat) => chat.persistSessionChanges("c1", { title: "Boats" }), "Failed to update thread."],
  ["a deleted message", "updateSession", (chat) => chat.handleDeleteMessage(1), "The message was not deleted"],
  ["a second reply", "addMessageVariant", (chat) => chat.handleAddVariant(1, { ref: "b", name: "B", engine: "mlx", warm: true, active: false }), "Variant generation failed"],
  ["a critique", "delveMessage", (chat) => chat.handleDelveMessage(1), "Delve failed"],
  ["a fork", "forkChatSession", (chat) => chat.handleForkAtMessage(1), "Fork failed"],
  ["a document", "uploadSessionDocument", (chat) => chat.handleChatFileDrop([new File(["a"], "boats.md")] as unknown as FileList), "Upload failed"],
];

describe("something else that was asked for", () => {
  it.each(asks)("%s that fails says what the backend said, and else what did not work", async (_what, call, ask, otherwise) => {
    const page = await openChatPage();
    (api[call] as ReturnType<typeof vi.fn>).mockRejectedValueOnce(new Error("disk full"));
    await page.act(ask);
    expect(page.error).toBe("disk full");
    (api[call] as ReturnType<typeof vi.fn>).mockRejectedValueOnce("odd");
    await page.act(ask);
    expect(page.error).toBe(otherwise);
    expect(page.messages()).toEqual([question, answer]);
  });

  // The composer does it for a document, which may come with files that are refused at once.
  it.each(asks.filter(([what]) => what !== "a document"))("%s that works puts away the error of the time before", async (_what, call, ask) => {
    const page = await openChatPage();
    (api[call] as ReturnType<typeof vi.fn>).mockRejectedValueOnce(new Error("disk full")).mockResolvedValueOnce(thread("c1"));
    await page.act(ask);
    expect(page.error).toBe("disk full");
    await page.act(ask);
    expect(page.error).toBeNull();
  });

  it("so does putting a deleted message back", async () => {
    const page = await openChatPage();
    let putBack: (() => void) | null = null;
    api.updateSession.mockResolvedValueOnce(thread("c1", { messages: [question] }));
    await page.act(async (chat) => { putBack = await chat.handleDeleteMessage(1); });
    api.updateSession.mockRejectedValueOnce(new Error("disk full")).mockResolvedValueOnce(thread("c1"));
    await page.act(() => putBack?.());
    expect(page.error).toBe("The message could not be put back.");
    await page.act(() => putBack?.());
    expect(page.error).toBeNull();
  });

  it("a chat is deleted some seconds after the click: only its own error goes then, and what was typed in it with the chat", async () => {
    const page = await openChatPage();
    await page.act((chat) => chat.draftMessage.open("c1", false, []));
    await page.act((chat) => chat.setDraftMessage("for c1"));
    await page.act((chat) => chat.draftMessage.open("c2", false, []));
    const kept = () => {
      page.chat.draftMessage.open("c1", false, []);
      const text = page.chat.draftMessage.get();
      page.chat.draftMessage.open("c2", false, []);
      return text;
    };
    api.deleteSession.mockRejectedValueOnce(new Error("disk full")).mockResolvedValue(undefined);
    await page.act((chat) => chat.handleDeleteSession("c1"));
    expect([page.error, kept()]).toEqual(["Failed to delete the chat.", "for c1"]);
    await page.act((chat) => chat.handleDeleteSession("c1"));
    expect([page.error, kept()]).toEqual([null, ""]);
    await page.send("Hello");
    await page.brings((say) => say.onError("no room", { kind: "refused" }));
    await page.act((chat) => chat.handleDeleteSession("c3"));
    expect(page.error).toBe("Chat error: no room");
  });

  it("a chat that is not deleted stays, and a load without a model says to choose one", async () => {
    api.deleteSession.mockRejectedValue(new Error("disk full"));
    const page = await openChatPage({ model: null, chats: [thread("c1", { modelRef: null })] });
    await page.act((chat) => chat.handleDeleteSession("c1"));
    expect([page.error, page.workspace.chatSessions.length]).toEqual(["Failed to delete the chat.", 1]);
    await page.act((chat) => chat.handleLoadStoppedModel());
    expect([page.error, page.load.mock.calls.length]).toEqual(["Choose a model for this thread before loading it.", 0]);
  });
});

describe("a dropped file", () => {
  const picture = (name: string, type = "image/png", size = 1) => Object.defineProperty(new File(["a"], name, { type }), "size", { value: size });
  const drop = async (files: File[], sees: boolean | "off" | undefined) => {
    vi.stubGlobal("FileReader", class {
      result = "";
      onload: () => void = () => undefined;
      readAsDataURL(file: File) { this.result = `data:;base64,${file.name}`; this.onload(); }
    });
    api.uploadSessionDocument.mockResolvedValue({} as never);
    const capabilities = sees === undefined ? null : { supportsVision: sees === true } as never;
    const page = await openChatPage({ model: { ...loaded, capabilities, visionAvailable: sees === "off", visionEnabled: false } });
    await page.act((chat) => chat.handleChatFileDrop(files as unknown as FileList));
    return page;
  };

  it("goes with the next message when it is a picture, and to the chat when it is a document", async () => {
    const page = await drop([picture("a.png"), new File(["a"], "Boats.MD"), picture("b.webp", "image/webp")], true);
    expect(page.chat.pendingImages).toEqual(["a.png", "b.webp"]);
    expect(api.uploadSessionDocument.mock.calls.map(([id, file]) => [id, file.name])).toEqual([["c1", "Boats.MD"]]);
    expect(page.error).toBeNull();
    expect(page.refresh).toHaveBeenCalledWith("c1");
  });

  it.each([[true, 1], [undefined, 1], ["off" as const, 1], [false, 0]])("a picture is taken when the model sees, may see, or would with Vision on (%s)", async (sees, taken) => {
    const page = await drop([picture("a.png")], sees);
    expect([page.chat.pendingImages.length, page.error === null]).toEqual([taken, taken === 1]);
  });

  it.each([
    ["a picture of another kind", picture("a.tiff", "image/tiff")],
    ["a picture above 10 MB", picture("a.png", "image/png", 10 * 1024 * 1024 + 1)],
    ["a program", new File(["a"], "a.exe")],
  ])("%s is refused, and what came with it is taken", async (_what, file) => {
    const page = await drop([file, picture("b.png")], true);
    expect(page.chat.pendingImages).toEqual(["b.png"]);
    expect(page.error).not.toBeNull();
    expect(api.uploadSessionDocument).not.toHaveBeenCalled();
  });

  it("that has no text says so for each of them, beside what was refused at once", async () => {
    api.uploadSessionDocument.mockRejectedValueOnce(new api.DocumentWithoutText("no text"));
    api.uploadSessionDocument.mockRejectedValueOnce(new api.DocumentWithoutText("no text"));
    const page = await drop([new File(["a"], "a.exe"), new File([""], "scan.pdf"), new File([""], "empty.txt")], true);
    for (const name of ["a.exe", "scan.pdf", "empty.txt"]) expect(page.error).toContain(name);
    expect(page.error).toContain("no text the model could read");
  });
});

describe("in another language", () => {
  const marked = (texts: unknown): unknown => (typeof texts === "string"
    ? `[de] ${texts}`
    : Object.fromEntries(Object.entries(texts as object).map(([key, value]) => [key, marked(value)])));
  beforeAll(async () => {
    i18next.addResourceBundle("de", "chat", marked(i18next.getResourceBundle("en", "chat")), true, true);
    await i18next.changeLanguage("de");
  });
  afterAll(async () => {
    await i18next.changeLanguage("en");
    i18next.removeResourceBundle("de", "chat");
  });

  it.each(asks)("%s that fails is said in it", async (_what, call, ask) => {
    const page = await openChatPage();
    (api[call] as ReturnType<typeof vi.fn>).mockRejectedValueOnce("odd");
    await page.act(ask);
    expect(page.error).toMatch(/^\[de\] /);
  });

  it("so are a chat that is not deleted, a load without a model and a file that is refused", async () => {
    api.deleteSession.mockRejectedValue(new Error("disk full"));
    const page = await openChatPage({ model: null, chats: [thread("c1", { modelRef: null })] });
    const said: (string | null)[] = [];
    const says = async (ask: (chat: Chat) => unknown) => { await page.act(ask); said.push(page.error); };
    await says((chat) => chat.handleDeleteSession("c1"));
    await says((chat) => chat.handleLoadStoppedModel());
    await says((chat) => chat.handleChatFileDrop([new File(["a"], "a.exe")] as unknown as FileList));
    expect(said).toEqual([1, 2, 3].map(() => expect.stringMatching(/^\[de\] /)));
    expect(new Set(said).size).toBe(3);
  });

  it.each([new Error("disk full"), new Error("Failed to fetch"), new Error("Request failed with status 409")])("so is a message that is not sent (%s)", async (why) => {
    api.createSession.mockRejectedValue(why);
    const page = await openChatPage({ chats: [] });
    await page.send("Hello");
    expect(page.error).toMatch(/^\[de\] /);
  });

  it.each([undefined, "port in use"])("so is the answer without a backend (%s)", async (startupError) => {
    api.checkBackend.mockResolvedValue(false);
    api.getTauriBackendInfo.mockResolvedValue({ managedByTauri: false, startupError } as never);
    const page = await openChatPage({ online: false });
    await page.send("Hello");
    expect(page.reply()?.text).toMatch(/^\[de\] /);
    expect(page.error ?? "[de] ").toMatch(/^\[de\] /);
  });
});
