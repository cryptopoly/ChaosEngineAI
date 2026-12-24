import { afterEach, describe, expect, it } from "vitest";
// First: it puts the stand-in for the backend in place.
import { answer, api, closeChatPage, loaded, openChatPage, question, replies, thread } from "./chatPage";
import type { GenerateResponse, StudioPlan, ToolCallInfo } from "../../types";
import { emptyWorkspace } from "../../defaults";
import { RETRY_STOP_MS } from "../../features/chat/chatTurns";
import { pass } from "./renderHook";

// What each event of a reply's stream does to the page, in the usual order and in every other one (FE-8).
afterEach(closeChatPage);

const busyRuntime = { ...emptyWorkspace.runtime, loadedModel: loaded, serverReady: true, requestsServed: 5 };
const saved = (id: string, text: string, more = {}): GenerateResponse => {
  const reply = { id: "new-reply", role: "assistant" as const, text, metrics: null };
  const session = thread(id, { title: "Named by the backend", messages: [question, answer, { ...question, id: "new", text: "Hello" }, reply], ...more });
  return { session, assistant: reply, runtime: busyRuntime };
};
const card: ToolCallInfo = { id: "t1", name: "web_search", arguments: { q: "boats" }, result: "", elapsed: 0, startedAt: 10, running: true };
const plan = { planId: "p1", items: [], status: "pending" } as unknown as StudioPlan;
const texts = (messages: { text: string }[] | undefined) => messages?.map((message) => message.text);

/** A page on which "Hello" was sent to the chat c1 and its reply has begun. */
async function sent(given: Parameters<typeof openChatPage>[0] = {}) {
  const page = await openChatPage(given);
  await page.send("Hello");
  return page;
}

describe("a reply as it arrives", () => {
  it("starts empty under the message, in the prompt phase, and the chat counts as busy", async () => {
    const page = await sent();
    expect(texts(page.messages())).toEqual(["First question", "First answer", "Hello", ""]);
    expect(page.reply()).toMatchObject({ role: "assistant", id: `${page.messages()![2].id}-reply`, streamPhase: "prompt_eval", reasoningDone: true });
    expect(page.chat.chatBusySessionId).toBe("c1");
    expect(page.chat.draftMessage.get()).toBe("");
  });

  it("gets its words one after another, and the thinking before them", async () => {
    const page = await sent();
    await page.brings((say) => say.onPhase("generating", 0.4));
    await page.brings((say) => { say.onReasoning("Let me "); say.onReasoning("see."); });
    expect(page.reply()).toMatchObject({ reasoning: "Let me see.", reasoningDone: false, text: "", streamPhase: "generating" });
    await page.brings((say) => { say.onReasoningDone(); say.onToken("Two "); say.onToken("boats"); });
    expect(page.reply()).toMatchObject({ reasoning: "Let me see.", reasoningDone: true, text: "Two boats" });
  });

  it("changes nothing but its own message, once for each word (PF-7)", async () => {
    const page = await sent();
    const before = page.workspace.chatSessions;
    const { changes } = page;
    await page.brings((say) => say.onToken("Two"));
    expect(page.changes - changes).toBe(1);
    const [now, then] = [page.workspace.chatSessions, before];
    expect(now[1]).toBe(then[1]);
    expect(now[0].messages.map((message, n) => message === then[0].messages[n])).toEqual([true, true, true, false]);
  });

  it("keeps the chances of each token, the advice and the warnings", async () => {
    const page = await sent();
    const token = (text: string) => ({ token: text, logprob: -0.1, alternatives: [] });
    const advice = { level: "slower", message: "Busy" } as never;
    const { changes } = page;
    await page.brings((say) => {
      say.onTokenLogprobs([token("a")]);
      say.onTokenLogprobs([]);
      say.onTokenLogprobs([token("b"), token("c")]);
      say.onAdvice(advice);
      say.onPanic({ message: "Memory", availableGb: 0.2 });
      say.onThermalWarning({ state: "critical", message: "Hot" });
    });
    expect(page.reply()?.tokenLogprobs?.map((entry) => entry.token)).toEqual(["a", "b", "c"]);
    expect(page.changes - changes).toBe(5); // none for the empty batch
    expect(page.reply()).toMatchObject({ busyAdvice: advice, panic: { message: "Memory", availableGb: 0.2 }, thermalWarning: { state: "critical", message: "Hot" } });
    expect(page.error).toBeNull();
  });

  it("shows a tool's card while it runs, how far it is, and its answer in the same card", async () => {
    const page = await sent();
    await page.brings((say) => say.onToolCallStart(card));
    expect(page.reply()?.toolCalls).toEqual([card]);
    await page.brings((say) => {
      say.onToolCallProgress({ id: "t1", name: "web_search", data: { state: "running" } });
      say.onToolCallProgress({ id: "another", name: "web_search", data: { state: "running" } });
    });
    expect(page.reply()?.toolCalls).toEqual([{ ...card, renderAs: "studio", data: { state: "running" } }]);
    const result = { ...card, running: undefined, startedAt: null, result: "3 boats", elapsed: 2 };
    await page.brings((say) => { say.onToolCallResult(result); say.onToolCallResult({ ...result, id: "t2" }); });
    expect(page.reply()?.toolCalls).toEqual([{ ...result, startedAt: 10 }, { ...result, id: "t2" }]);
  });

  it("shows a plan once, asked and then decided", async () => {
    const page = await sent();
    await page.brings((say) => say.onStudioPlan(plan));
    expect(page.reply()?.studioPlans).toEqual([plan]);
    const decided = { ...plan, status: "approved" } as unknown as StudioPlan;
    await page.brings((say) => say.onStudioPlanResolved(decided));
    expect(page.reply()?.studioPlans).toEqual([decided]);
  });

  it("is the backend's saved copy when it is done, and the next message has the chat's model again", async () => {
    const page = await openChatPage();
    await page.act((chat) => chat.setOneTurnOverride({ ref: "org/model-b", name: "B", engine: "mlx", warm: true, active: false }));
    await page.send("Hello");
    await page.brings((say) => { say.onToken("Two boa"); say.onDone(saved("c1", "Two boats")); });
    expect(texts(page.messages())).toEqual(["First question", "First answer", "Hello", "Two boats"]);
    expect(page.workspace.chatSessions.map((chat) => chat.title)).toEqual(["Named by the backend", "Thread c2"]);
    expect([page.workspace.runtime.requestsServed, page.workspace.server.status]).toEqual([5, "running"]);
    expect([page.chat.oneTurnOverride, page.chat.activeChatId]).toEqual([null, "c1"]);
    await page.brings(() => replies[0].close());
    expect(page.chat.chatBusySessionId).toBeNull();
  });

  it("says that the chats cannot be saved, and goes on", async () => {
    const page = await sent();
    await page.brings((say) => { say.onNotSaved(); say.onToken("Two"); });
    expect([page.workspace.chatsNotSaved, page.error]).toEqual([true, null]); // the notice on every page says it
    expect(page.reply()?.text).toBe("Two");
  });
});

describe("a reply in an odd order", () => {
  it("a word after the end still lands in the reply, and nothing else moves", async () => {
    const page = await sent();
    await page.brings((say) => { say.onDone(saved("c1", "Two boats")); say.onToken("!"); });
    expect(texts(page.messages())).toEqual(["First question", "First answer", "Hello", "Two boats!"]);
    expect(texts(page.messages("c2"))).toEqual(["First question", "First answer"]);
  });

  it("thinking after words opens the thinking again", async () => {
    const page = await sent();
    await page.brings((say) => { say.onReasoningDone(); say.onToken("Two"); say.onReasoning("Hm."); });
    expect(page.reply()).toMatchObject({ text: "Two", reasoning: "Hm.", reasoningDone: false });
  });

  it("an error in the middle keeps the words, marked as cut, and later words do not lift the mark", async () => {
    const page = await sent();
    await page.brings((say) => { say.onToken("Two "); say.onError("out of memory", { kind: "failed" }); });
    expect(page.reply()).toMatchObject({ text: "Two ", cut: { reason: "failed" } });
    expect(page.error).toBe("Chat error: out of memory");
    await page.brings((say) => say.onToken("boats"));
    expect(page.reply()).toMatchObject({ text: "Two boats", cut: { reason: "failed" } });
  });

  it.each([
    ["the thinking", (say: { onReasoning: (text: string) => void }) => say.onReasoning("Hm.")],
    ["a tool's card", (say: { onToolCallStart: (call: ToolCallInfo) => void }) => say.onToolCallStart(card)],
    ["a plan", (say: { onStudioPlan: (plan: StudioPlan) => void }) => say.onStudioPlan(plan)],
  ])("an error before any word keeps %s", async (_what, first) => {
    const page = await sent();
    await page.brings((say) => { first(say); say.onError("no", { kind: "failed" }); });
    expect(page.reply()?.cut).toEqual({ reason: "failed" });
  });

  it("an error before anything takes the empty reply away and leaves the message; later events find no reply", async () => {
    const page = await sent();
    await page.brings((say) => { say.onError("no", { kind: "failed" }); say.onToken("Two"); say.onReasoning("Hm."); say.onCancelled(); });
    expect(texts(page.messages())).toEqual(["First question", "First answer", "Hello"]);
  });

  it("an error with the chat and the runtime as they are now shows those", async () => {
    const page = await sent();
    const { session } = saved("c1", "Two, as saved");
    await page.brings((say) => { say.onToken("Two"); say.onError("no", { kind: "failed", session, runtime: { ...busyRuntime, loadedModel: null } }); });
    expect(page.reply()).toEqual(session.messages[3]);
    expect(page.workspace.runtime.loadedModel).toBeNull();
  });

  it("an engine that stopped has its own notice in place of an error, until a model is loaded", async () => {
    const page = await sent();
    await page.brings((say) => say.onError("no", { kind: "failed", modelStopped: "Model A", runtime: { ...busyRuntime, loadedModel: null } }));
    expect([page.chat.stoppedModel, page.error]).toEqual([{ name: "Model A", sessionId: "c1" }, null]);
    await page.send("Again");
    expect(page.chat.stoppedModel).toBeNull();
  });

  it.each([
    ["silent", "Nothing came from the model for a long time, so the reply was ended."],
    ["cut", "The connection to the backend closed before the reply was finished."],
  ] as const)("a %s stream says so in plain words", async (kind, text) => {
    const page = await sent();
    await page.brings((say) => { say.onToken("Two"); say.onError("detail", { kind }); });
    expect([page.error, page.reply()?.cut]).toEqual([text, { reason: "failed" }]);
  });

  it("a chat deleted while it streams stays gone", async () => {
    api.deleteSession.mockResolvedValue(undefined);
    const page = await sent();
    await page.act((chat) => chat.handleDeleteSession("c1"));
    expect(api.cancelChatGeneration).toHaveBeenCalledWith("c1");
    await page.brings((say) => { say.onToken("Two"); say.onDone(saved("c1", "Two boats")); });
    expect(page.workspace.chatSessions.map((chat) => chat.id)).toEqual(["c2"]);
    expect([page.chat.activeChatId, page.chat.chatBusySessionId]).toEqual(["c2", null]);
  });

  it("a chat that is left while it streams goes on, and the open one stays open and as it was", async () => {
    const page = await sent();
    await page.act((chat) => chat.setActiveChatId("c2"));
    await page.brings((say) => { say.onReasoning("Hm."); say.onToken("Two "); say.onPhase("generating"); });
    expect(page.reply("c1")).toMatchObject({ text: "Two ", reasoning: "Hm." });
    expect(texts(page.messages("c2"))).toEqual(["First question", "First answer"]);
    await page.brings((say) => say.onDone(saved("c1", "Two boats")));
    expect([page.chat.activeChatId, page.reply("c1")?.text, page.reply("c2")?.text]).toEqual(["c2", "Two boats", "First answer"]);
  });

  it("two chats that stream at once each get their own words", async () => {
    const page = await sent();
    await page.act((chat) => chat.setActiveChatId("c2"));
    await page.send("Hello to you");
    await page.brings((say) => say.onToken("one"), 0);
    await page.brings((say) => say.onToken("two"), 1);
    await page.brings((say) => say.onError("no", { kind: "failed" }), 0);
    expect([page.reply("c1"), page.reply("c2")]).toMatchObject([{ text: "one", cut: { reason: "failed" } }, { text: "two" }]);
    expect(page.reply("c2")?.cut).toBeUndefined();
  });
});

describe("a message the backend did not take", () => {
  it("goes back to the composer, before what was typed meanwhile, with its pictures", async () => {
    const page = await openChatPage();
    await page.act((chat) => { chat.setDraftMessage(" Hello "); chat.setPendingImages(["aGk="]); });
    await page.send();
    expect([page.chat.draftMessage.get(), page.chat.pendingImages]).toEqual(["", []]);
    await page.act((chat) => { chat.setDraftMessage("and more"); chat.setPendingImages(["bW8="]); });
    await page.brings((say) => say.onError("Another reply is running", { kind: "refused" }));
    expect(page.chat.draftMessage.get()).toBe(" Hello \n\nand more");
    expect(page.chat.pendingImages).toEqual(["aGk=", "bW8="]);
    expect(page.messages()).toEqual([question, answer]);  // the earlier reply is not marked as cut off
    expect(page.error).toBe("Chat error: Another reply is running");
  });

  it("does not, when it was spoken in a call", async () => {
    const page = await openChatPage();
    await page.send("Hello", { voice: true });
    await page.brings((say) => say.onError("Failed to fetch", { kind: "refused" }));
    expect(page.chat.draftMessage.get()).toBe("");
    expect(texts(page.messages())).toEqual(["First question", "First answer"]);
    expect(page.error).toMatch(/^The backend is not answering, so the message was not sent\./);
  });
});

describe("Stop", () => {
  it("ends the stream at once, keeps the words and marks them", async () => {
    const page = await sent();
    await page.brings((say) => say.onToken("Two "));
    await page.act((chat) => chat.cancelGeneration());
    expect(api.cancelChatGeneration.mock.calls).toEqual([["c1"]]);
    expect(page.reply()).toMatchObject({ text: "Two ", cut: { reason: "stopped" } });
    expect([page.chat.chatBusySessionId, page.error]).toEqual([null, null]);
  });

  it("before any word leaves the message alone, and does not look for its reply elsewhere", async () => {
    const page = await sent();
    await page.act((chat) => chat.cancelGeneration());
    expect(texts(page.messages())).toEqual(["First question", "First answer", "Hello"]);
    expect(api.fetchStudioTurn).not.toHaveBeenCalled();
  });

  it("while the model loads ends the load, and the message goes back to the composer", async () => {
    let answers: (result: { ok: boolean }) => void = () => undefined;
    const page = await openChatPage({ model: null, load: () => new Promise((resolve) => { answers = resolve; }) });
    api.cancelModelLoad.mockResolvedValue(undefined as never);
    await page.act((chat) => { chat.setDraftMessage("Hello"); });
    await page.send();
    await page.act((chat) => chat.cancelGeneration());
    expect([api.cancelModelLoad.mock.calls.length, page.endLoad.mock.calls.length]).toEqual([1, 1]);
    await page.act(() => answers({ ok: true })); // it had just ended
    expect(replies).toHaveLength(0);
    expect(page.chat.draftMessage.get()).toBe("Hello");
    expect(texts(page.messages())).toEqual(["First question", "First answer"]);
    expect([page.error, page.chat.chatBusySessionId]).toEqual([null, null]);
  });
});

describe("Stop before there is a stream", () => {
  it("takes the message back when the backend was still looked for", async () => {
    let answers: (online: boolean) => void = () => undefined;
    api.checkBackend.mockImplementation(() => new Promise((resolve) => { answers = resolve; }));
    const page = await openChatPage({ online: false });
    await page.act((chat) => chat.setDraftMessage("Hello"));
    await page.send();
    await page.act((chat) => chat.cancelGeneration());
    await page.act(() => answers(true));
    expect([replies.length, page.chat.draftMessage.get(), page.chat.chatBusySessionId, page.error]).toEqual([0, "Hello", null, null]);
    expect(texts(page.messages())).toEqual(["First question", "First answer"]);
  });
});

describe("Retry", () => {
  const long = [question, answer, { ...question, id: "q2", text: "Second question" }, { ...answer, id: "q2-reply", text: "Second answer" }];

  it("shows the thread up to the question again, and the new reply under it", async () => {
    const page = await openChatPage({ chats: [thread("c1", { messages: long })] });
    await page.act((chat) => chat.handleRetryMessage(1));
    expect(texts(page.messages())).toEqual(["First question", ""]);
    expect(replies[0].asked.replaces).toEqual(["q1", "q1-reply", "q2", "q2-reply"]);
    await page.brings((say) => { say.onToken("Better"); say.onDone(saved("c1", "Better answer", { messages: [question, { ...answer, text: "Better answer" }] })); });
    expect(texts(page.messages())).toEqual(["First question", "Better answer"]);
  });

  it("stopped before a word, with only thinking and blanks so far, leaves the thread as it was", async () => {
    const page = await openChatPage({ chats: [thread("c1", { messages: long })] });
    await page.act((chat) => chat.handleRetryMessage(3));
    await page.brings((say) => { say.onReasoning("Hm."); say.onToken(" \n"); });
    await page.act((chat) => chat.cancelGeneration());
    expect(page.chat.chatBusySessionId).toBe("c1"); // the backend may still say which reply stays
    await pass(RETRY_STOP_MS);
    expect(page.messages()).toEqual(long);
    expect(page.chat.chatBusySessionId).toBeNull();
  });

  it("stopped after a word keeps the new reply", async () => {
    const page = await openChatPage({ chats: [thread("c1", { messages: long })] });
    await page.act((chat) => chat.handleRetryMessage(3));
    await page.brings((say) => { say.onToken("Bet"); say.onToken(" "); });
    await page.act((chat) => chat.cancelGeneration());
    await page.brings((say) => say.onCancelled()); // the backend said so before the window gave up
    expect(texts(page.messages())).toEqual(["First question", "First answer", "Second question", "Bet "]);
    expect(page.reply()?.cut).toEqual({ reason: "stopped" });
  });

  it("that fails or is refused leaves the thread as it was, and the composer too", async () => {
    const page = await openChatPage({ chats: [thread("c1", { messages: long })] });
    await page.act((chat) => chat.setDraftMessage("Half a thought"));
    await page.act((chat) => chat.handleRetryMessage(3));
    await page.brings((say) => { say.onReasoning("Hm."); say.onError("no", { kind: "failed" }); });
    expect(page.messages()).toEqual(long);
    await page.brings(() => replies[0].close());
    await page.act((chat) => chat.handleRetryMessage(3));
    await page.brings((say) => say.onError("no", { kind: "refused" }));
    expect([page.messages(), page.chat.draftMessage.get()]).toEqual([long, "Half a thought"]);
  });
});
