import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DraftText } from "../draftText";

let stored: Map<string, string>;
beforeEach(() => {
  stored = new Map();
  vi.stubGlobal("window", {
    localStorage: {
      getItem: (key: string) => stored.get(key) ?? null,
      setItem: (key: string, value: string) => void stored.set(key, value),
      removeItem: (key: string) => void stored.delete(key),
    },
  });
});
afterEach(() => void vi.unstubAllGlobals());

describe("DraftText (PF-7)", () => {
  it("takes a text or a change of it, and tells its followers only when it is another", () => {
    const draft = new DraftText();
    const follow = vi.fn();
    const stop = draft.subscribe(follow);
    draft.set("Half a");
    draft.set((typed) => `${typed} thought`);
    draft.set("Half a thought");
    expect(draft.get()).toBe("Half a thought");
    expect(follow).toHaveBeenCalledTimes(2);
    stop();
    draft.set("");
    expect(follow).toHaveBeenCalledTimes(2);
    expect(draft.get()).toBe("");
  });
});

describe("one draft per chat (CHAT-20)", () => {
  it("shows each chat its own text and pictures", () => {
    const draft = new DraftText();
    draft.open("a", false, []);
    draft.set("for A");
    expect(draft.open("b", false, ["picture of A"])).toEqual([]);
    expect(draft.get()).toBe("");
    draft.set("for B");
    expect(draft.open("a", false, [])).toEqual(["picture of A"]);
    expect(draft.get()).toBe("for A");
    expect(draft.open("a", false, ["picture of A"])).toBeNull();
  });

  it("has the text again after a reload, and not once it was sent or its chat deleted", () => {
    const before = new DraftText();
    before.open("a", false, []);
    before.set("for A");
    before.open("b", false, []);
    before.set("for B");
    before.set("");

    const draft = new DraftText();
    draft.open(undefined, false, []); // the chats are not read yet
    draft.open("b", false, []);
    expect(draft.get()).toBe("");
    draft.open("a", false, []);
    expect(draft.get()).toBe("for A");
    draft.open("b", false, []);
    draft.forget("a");
    draft.open("a", false, []);
    expect(draft.get()).toBe("");
    expect(stored.size).toBe(0);
  });

  it("keeps the text of a new thread for the next new thread, and takes it along when the thread is saved", () => {
    const draft = new DraftText();
    draft.open("draft-1", true, []);
    draft.set("a plan");
    draft.open("a", false, []);
    expect(draft.get()).toBe("");
    draft.open("draft-2", true, []); // the first one is gone with the switch
    expect(draft.get()).toBe("a plan");
    expect(draft.open("draft-2", false, ["picture"])).toBeNull(); // a document saved it
    expect(draft.get()).toBe("a plan");
    expect([...stored]).toEqual([["chat.draft.draft-2", "a plan"]]);
  });

  it("takes along what was typed before there was a chat, but not the kept text of a new thread", () => {
    const typed = new DraftText();
    typed.set("typed while the chats load");
    typed.open("a", false, []);
    expect(typed.get()).toBe("typed while the chats load");

    stored = new Map([["chat.draft.new", "a plan"]]);
    const kept = new DraftText();
    expect(kept.get()).toBe("a plan");
    kept.open("a", false, []);
    expect(kept.get()).toBe("");
    kept.open("draft-3", true, []);
    expect(kept.get()).toBe("a plan");
  });

  it("puts a message that was not taken back into its own chat", () => {
    const draft = new DraftText();
    draft.open("a", false, []);
    expect(draft.putBack("a", false, "question", ["p"])).toBe(false);
    expect(draft.get()).toBe("question");
    draft.open("b", false, []);
    draft.set("for B");
    expect(draft.putBack("a", false, "first", ["p"])).toBe(true);
    expect(draft.get()).toBe("for B");
    expect(draft.open("a", false, [])).toEqual(["p"]);
    expect(draft.get()).toBe("first\n\nquestion");
    expect(draft.putBack("draft-4", true, "new one", [])).toBe(true);
    draft.open("draft-5", true, ["p"]);
    expect(draft.get()).toBe("new one");
  });

  it("puts a first message back into the composer while its chat is not open yet", () => {
    const draft = new DraftText();
    expect(draft.putBack("a", false, "question", [])).toBe(false);
    draft.open("a", false, []);
    expect(draft.get()).toBe("question");
  });

  it("works without a storage", () => {
    vi.stubGlobal("window", { get localStorage() { throw new Error("denied"); } });
    const draft = new DraftText();
    draft.open("a", false, []);
    draft.set("text");
    draft.open("b", false, []);
    expect(draft.get()).toBe("");
    draft.open("a", false, []);
    expect(draft.get()).toBe("text");
  });
});
