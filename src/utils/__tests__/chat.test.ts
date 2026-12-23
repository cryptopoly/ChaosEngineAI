import { describe, expect, it } from "vitest";

import { isBehind, isUnsavedEmptySession, mergeBackendSessions, mergeReadSession, retryTurn, sessionPreview, sortSessions, titleFromPrompt, uniqueSessionTitle, updateSessionCopy, upsertSession } from "../chat";
import type { ChatMessage, ChatSession, SessionDocument } from "../../types";

function makeSession(overrides: Partial<ChatSession>): ChatSession {
  return {
    id: "a",
    title: "Test",
    updatedAt: new Date().toISOString(),
    model: "test-model",
    cacheLabel: "none",
    messages: [],
    ...overrides,
  };
}

describe("sortSessions()", () => {
  it("places pinned sessions before unpinned", () => {
    const sessions = [
      makeSession({ id: "a", pinned: false }),
      makeSession({ id: "b", pinned: true }),
      makeSession({ id: "c", pinned: false }),
    ];
    const sorted = sortSessions(sessions);
    expect(sorted[0].id).toBe("b");
  });

  it("preserves relative order among same-pin-status sessions", () => {
    const sessions = [
      makeSession({ id: "x", pinned: true }),
      makeSession({ id: "y", pinned: true }),
    ];
    const sorted = sortSessions(sessions);
    expect(sorted[0].id).toBe("x");
    expect(sorted[1].id).toBe("y");
  });

  it("does not mutate the original array", () => {
    const sessions = [
      makeSession({ id: "a", pinned: false }),
      makeSession({ id: "b", pinned: true }),
    ];
    const sorted = sortSessions(sessions);
    expect(sorted).not.toBe(sessions);
    expect(sessions[0].id).toBe("a");
  });

  it("handles empty array", () => {
    expect(sortSessions([])).toEqual([]);
  });

  it("treats undefined pinned as unpinned", () => {
    const sessions = [
      makeSession({ id: "a" }),
      makeSession({ id: "b", pinned: true }),
    ];
    const sorted = sortSessions(sessions);
    expect(sorted[0].id).toBe("b");
  });
});

describe("titleFromPrompt()", () => {
  it("builds a concise title from the useful prompt text", () => {
    expect(titleFromPrompt("Tell me about the weather today")).toBe("Weather today");
  });

  it("returns full text if fewer than the title word limit", () => {
    expect(titleFromPrompt("Hello world")).toBe("Hello world");
  });

  it("trims leading/trailing whitespace", () => {
    expect(titleFromPrompt("  spaced out  ")).toBe("Spaced out");
  });

  it("collapses multiple spaces between words", () => {
    expect(titleFromPrompt("a   b   c   d   e")).toBe("A b c d e");
  });

  it("strips polite request wrappers", () => {
    expect(titleFromPrompt("Please create a single-page dashboard for memory stats.")).toBe(
      "Create a single-page dashboard for memory",
    );
    expect(titleFromPrompt("Can we make it so that empty chats are not saved please?")).toBe(
      "Empty chats are not saved",
    );
  });

  it("returns 'New chat' for empty/whitespace-only input", () => {
    expect(titleFromPrompt("")).toBe("New chat");
    expect(titleFromPrompt("   ")).toBe("New chat");
  });

  it("adds a numeric suffix when the generated title already exists", () => {
    const sessions = [
      makeSession({ id: "a", title: "Explain how cache compression helps long" }),
      makeSession({ id: "b", title: "Explain how cache compression helps long (2)" }),
    ];
    expect(titleFromPrompt("Explain how cache compression helps long contexts.", sessions)).toBe(
      "Explain how cache compression helps long (3)",
    );
  });
});

describe("isUnsavedEmptySession()", () => {
  it("only treats empty draft sessions as unsaved", () => {
    expect(isUnsavedEmptySession(makeSession({ id: "draft-1" }))).toBe(true);
    expect(isUnsavedEmptySession(makeSession({ id: "session-1" }))).toBe(false);
    expect(isUnsavedEmptySession(makeSession({
      id: "draft-2",
      messages: [{ role: "user", text: "hi" } as any],
    }))).toBe(false);
  });
});

describe("mergeBackendSessions()", () => {
  const keepAll = () => true;
  const message = { role: "user", text: "hi" } as any;

  it("keeps the model picked for a draft when the backend makes its own copy (B1459)", () => {
    const mine = makeSession({ id: "draft-1", model: "Qwen4", modelRef: "Qwen4-35B-A3B-GGUF" });
    const theirs = makeSession({ id: "draft-1", model: "speridlabs/iris-3b", modelRef: "speridlabs/iris-3b" });
    const [merged] = mergeBackendSessions([mine], [theirs], keepAll);
    expect(merged.modelRef).toBe("Qwen4-35B-A3B-GGUF");
  });

  it("takes an attached file from the backend without its default model", () => {
    const documents = [{ id: "d1" } as any];
    const mine = makeSession({ id: "draft-1", modelRef: "picked" });
    const [merged] = mergeBackendSessions([mine], [makeSession({ id: "draft-1", modelRef: "default", documents })], keepAll);
    expect(merged.modelRef).toBe("picked");
    expect(merged.documents).toBe(documents);
  });

  it("takes the backend's copy once the thread has messages, unless this window is ahead", () => {
    const sent = makeSession({ id: "draft-1", modelRef: "backend", messages: [message, message] });
    expect(mergeBackendSessions([makeSession({ id: "draft-1", modelRef: "mine", messages: [message, message] })], [sent], keepAll)[0]).toBe(sent);
    const ahead = makeSession({ id: "draft-1", modelRef: "mine", messages: [message, message, message] });
    expect(mergeBackendSessions([ahead], [sent], keepAll)[0]).toBe(ahead);
  });

  it("keeps the thread a retry is written into, shorter than the saved one, until the reply ends", () => {
    const saved = makeSession({ id: "a", title: "New name", messages: [message, message, message, message] });
    const reply = { role: "assistant", text: "", streamPhase: "prompt_eval" } as any;
    const mine = makeSession({ id: "a", messages: [message, reply] });
    expect(mergeBackendSessions([mine], [saved], keepAll)[0]).toBe(mine);
    expect(updateSessionCopy([mine], saved)[0]).toEqual({ ...saved, messages: mine.messages }); // renamed meanwhile
    const stopped = makeSession({ id: "a", messages: [message, { ...reply, text: "So", cut: { reason: "stopped" } }] });
    expect(mergeBackendSessions([stopped], [saved], keepAll)[0]).toBe(saved);
    expect(updateSessionCopy([stopped], saved)[0]).toBe(saved);
    // Saved that way by an earlier version: nothing is being written there.
    const old = makeSession({ id: "a", messages: [message, reply] });
    expect(mergeBackendSessions([mine], [old], keepAll)[0]).toBe(old);
  });

  it("shows what a reply finished without this window has replaced, and what was deleted elsewhere (chat-end QA2 5)", () => {
    const thread = (...ids: string[]) => makeSession({ id: "a", messages: ids.map((id) => ({ ...message, id })) });
    const mine = thread("q1", "q1-reply", "q2", "q2-reply");
    for (const saved of [thread("new", "new-reply"), thread("q2", "q2-reply"), thread("q1", "q1-reply", "q2-reply")]) {
      expect(mergeBackendSessions([mine], [saved], keepAll)[0]).toBe(saved);
    }
    const older = thread("q1", "q1-reply", "q2"); // asked for before the reply was saved
    expect(mergeBackendSessions([mine], [older], keepAll)[0]).toBe(mine);
  });

  it("keeps threads only this window has when asked to", () => {
    const local = [makeSession({ id: "draft-1" }), makeSession({ id: "gone" })];
    const merged = mergeBackendSessions(local, [makeSession({ id: "a" })], (session) => session.id === "draft-1");
    expect(merged.map((session) => session.id)).toEqual(["a", "draft-1"]);
  });
});

describe("retryTurn()", () => {
  const thread = (...ids: string[]) => ids.map((id) => ({
    id, role: id.endsWith("-reply") ? "assistant" : "user", text: id, metrics: null }) as any);

  it("sends the reply's own question, and counts what comes after the reply", () => {
    const messages = thread("q1", "q1-reply", "q2", "q2-reply", "q3");
    expect(retryTurn(messages, 3)).toEqual({ question: 2, later: 1 });
    expect(retryTurn(messages, 1)).toEqual({ question: 0, later: 3 });
    expect(retryTurn(messages.slice(0, 4), 3)).toEqual({ question: 2, later: 0 });
  });

  it("sends the user's last message, when no reply came", () => {
    const messages = thread("q1", "q1-reply", "q2");
    expect(retryTurn(messages, 2)).toEqual({ question: 2, later: 0 });
    expect(retryTurn(messages, 0)).toBeNull();
    expect(retryTurn(messages, 3)).toBeNull();
  });

  it("takes no other question for one that was deleted (chat-end QA2 3)", () => {
    expect(retryTurn(thread("q1", "q1-reply", "q2-reply"), 2)).toBeNull();
    expect(retryTurn(thread("q1", "q2-reply"), 1)).toBeNull(); // the question before it had no reply
    expect(retryTurn(thread("q2-reply"), 0)).toBeNull();
  });

  it("goes by the place for messages of an earlier version", () => {
    const old = ["user", "assistant", "user", "assistant"].map((role, n) => ({ id: `m${n}`, role, text: "", metrics: null }) as any);
    expect(retryTurn(old, 3)).toEqual({ question: 2, later: 0 });
    expect(retryTurn([old[0], old[1], old[3]], 2)).toBeNull();
    expect(retryTurn([{ role: "user", text: "" }, { role: "assistant", text: "" }] as any, 1)).toEqual({ question: 0, later: 0 });
  });
});

describe("uniqueSessionTitle()", () => {
  it("returns the base title when it is unused", () => {
    expect(uniqueSessionTitle([makeSession({ id: "a", title: "Other chat" })], "Fresh title")).toBe("Fresh title");
  });

  it("skips the excluded session when checking suffixes", () => {
    const sessions = [
      makeSession({ id: "a", title: "Repeat me" }),
      makeSession({ id: "b", title: "Repeat me (2)" }),
    ];
    expect(uniqueSessionTitle(sessions, "Repeat me", "b")).toBe("Repeat me (2)");
  });
});

describe("upsertSession()", () => {
  it("prepends a new session", () => {
    const existing = [makeSession({ id: "a" })];
    const newSession = makeSession({ id: "b" });
    const result = upsertSession(existing, newSession);
    expect(result.length).toBe(2);
    expect(result[0].id).toBe("b");
    expect(result[1].id).toBe("a");
  });

  it("moves an existing session to the front when updated", () => {
    const sessions = [
      makeSession({ id: "a", title: "First" }),
      makeSession({ id: "b", title: "Second" }),
    ];
    const updated = makeSession({ id: "b", title: "Updated" });
    const result = upsertSession(sessions, updated);
    expect(result.length).toBe(2);
    expect(result[0].id).toBe("b");
    expect(result[0].title).toBe("Updated");
    expect(result[1].id).toBe("a");
  });

  it("handles empty sessions list", () => {
    const session = makeSession({ id: "x" });
    const result = upsertSession([], session);
    expect(result).toEqual([session]);
  });
});

describe("sessionPreview()", () => {
  it("returns text of the last message", () => {
    const session = makeSession({
      id: "a",
      messages: [
        { role: "user", text: "Hello" } as any,
        { role: "assistant", text: "Hi there" } as any,
      ],
    });
    expect(sessionPreview(session)).toBe("Hi there");
  });

  it("returns fallback for empty messages", () => {
    const session = makeSession({ id: "a", messages: [] });
    expect(sessionPreview(session)).toBe("No messages yet");
  });
});

describe("chats that are listed without their messages (PF-5)", () => {
  const keep = (session: ChatSession) => session.id.startsWith("draft-") || session.messages.length > 0;
  const said = (id: string, over: Partial<ChatMessage> = {}): ChatMessage => ({ id, role: "user", text: id, ...over });
  const answer = (id: string, over: Partial<ChatMessage> = {}): ChatMessage => ({ id, role: "assistant", text: id, ...over });
  const listed = (rev: string, messageCount: number, over: Partial<ChatSession> = {}) => makeSession({ rev, messageCount, unread: messageCount > 0 || undefined, ...over });
  const whole = (rev: string, messages: ChatMessage[], over: Partial<ChatSession> = {}) => makeSession({ rev, messageCount: messages.length, messages, ...over });
  const read = (rev: string, messages: ChatMessage[], over: Partial<ChatSession> = {}) => whole(rev, messages, { shownRev: rev, ...over });
  const merge = (mine: ChatSession, row: ChatSession) => mergeBackendSessions([mine], [row], keep)[0];
  const texts = (session: ChatSession) => session.messages.map((m) => m.text);

  it("a chat stays the same object, and so does the list, while nothing changes", () => {
    const local = [read("r-1", [said("q")]), listed("r-2", 4, { id: "b" })];
    const rows = [listed("r-1", 1, { messages: [] }), listed("r-2", 4, { id: "b" })];
    expect(mergeBackendSessions(local, rows, keep)).toBe(local);
  });

  it("an open chat takes the new title at once, keeps its messages and is behind until they are read again", () => {
    const mine = read("r-1", [said("q"), answer("a")]);
    expect(isBehind(mine)).toBe(false);
    const merged = merge(mine, listed("r-2", 3, { title: "Renamed" }));
    expect(merged.title).toBe("Renamed");
    expect(merged.messages).toBe(mine.messages);
    expect(merged.unread).toBeUndefined();
    expect(isBehind(merged)).toBe(true);
    const [now] = mergeReadSession([merged], whole("r-2", [said("q"), answer("a"), said("q2")]));
    expect(texts(now)).toEqual(["q", "a", "q2"]);
    expect(now.messages[1]).toBe(mine.messages[1]);
    expect(isBehind(now)).toBe(false);
  });

  it("an answer without a number (a saved change, the end of a reply) is read once more", () => {
    const saved = makeSession({ messages: [said("q"), answer("a")] });
    expect(isBehind(saved)).toBe(false);
    expect(isBehind(merge(saved, listed("r-3", 2)))).toBe(true);
  });

  it("a reply being written stays, whatever the list says", () => {
    const mine = read("r-1", [said("q"), answer("part", { streamPhase: "generating" })]);
    const merged = merge(mine, listed("r-9", 7, { title: "Other" }));
    expect({ ...merged, rev: "r-1" }).toEqual(mine);
    expect(isBehind(merged)).toBe(false);
    expect(texts(mergeReadSession([merged], whole("r-9", [said("q")]))[0])).toEqual(["q", "part"]);
  });

  it("a message that is not saved stays", () => {
    const mine = read("r-1", [said("q"), answer("a"), { role: "user", text: "not sent" }]);
    const merged = merge(mine, listed("r-2", 2));
    expect(merged.messages).toBe(mine.messages);
    expect(texts(mergeReadSession([merged], whole("r-2", [said("q"), answer("a")]))[0])).toEqual(["q", "a", "not sent"]);
  });

  it("a message deleted in another window goes here too once the chat is read", () => {
    const mine = read("r-1", [said("q"), answer("a"), said("q2")]);
    const [now] = mergeReadSession([merge(mine, listed("r-2", 2))], whole("r-2", [said("q"), said("q2")]));
    expect(texts(now)).toEqual(["q", "q2"]);
    expect(isBehind(now)).toBe(false);
  });

  it("what was sent before the earlier messages were there goes after them", () => {
    const sent = [said("q2"), answer("q2-reply", { text: "part", streamPhase: "generating" })];
    const mine = listed("r-1", 2, { messages: sent });
    expect(isBehind(mine)).toBe(true);
    const saved = whole("r-2", [said("q"), answer("a"), said("q2")]);
    const [now] = mergeReadSession([mine], saved);
    expect(texts(now)).toEqual(["q", "a", "q2", "part"]);
    expect(isBehind(now)).toBe(false);
    // Never sent (the backend was away): the bubbles have no id.
    const note = [{ role: "user" as const, text: "lost" }, { role: "assistant" as const, text: "not answering" }];
    expect(texts(mergeReadSession([listed("r-1", 2, { messages: note })], whole("r-1", [said("q"), answer("a")]))[0]))
      .toEqual(["q", "a", "lost", "not answering"]);
  });

  it("an answer to a saved change keeps a streamed chat waiting for its earlier messages", () => {
    const streaming = listed("r-1", 2, { messages: [said("q2"), answer("part", { streamPhase: "generating" })] });
    const [now] = updateSessionCopy([streaming], makeSession({ title: "Pinned", messages: [said("q"), answer("a"), said("q2")] }));
    expect(isBehind(now)).toBe(true);
  });

  it("a chat that got its first messages elsewhere is read; one that lost them all is empty", () => {
    expect(merge(read("r-1", []), listed("r-2", 2))).toMatchObject({ unread: true, messages: [] });
    const emptied = merge(listed("r-1", 2), listed("r-2", 0, { shownRev: "r-2" }));
    expect(emptied.unread).toBeUndefined();
    expect(isBehind(emptied)).toBe(false);
  });

  it("a draft keeps the model picked here while the backend's copy is empty, and is no empty draft with messages", () => {
    const documents = [{ id: "d1" } as SessionDocument];
    const mine = makeSession({ id: "draft-1", modelRef: "picked" });
    const merged = merge(mine, listed("r-1", 0, { id: "draft-1", modelRef: "default", documents }));
    expect(merged).toMatchObject({ modelRef: "picked", documents });
    expect(isBehind(merged)).toBe(false);
    expect(isUnsavedEmptySession(listed("r-1", 2, { id: "draft-1" }))).toBe(false);
  });

  it("a chat deleted elsewhere leaves the list, unless it is open here", () => {
    const opened = read("r-1", [said("q")]);
    expect(mergeBackendSessions([opened, listed("r-2", 5, { id: "b" })], [], keep)).toEqual([opened]);
  });
});
