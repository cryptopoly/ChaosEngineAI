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
    expect(draft.putBack("a", false, "question", ["p"])).toEqual(["p"]);
    expect(draft.get()).toBe("question");
    draft.open("b", false, []);
    draft.set("for B");
    expect(draft.putBack("a", false, "first", ["p"])).toEqual([]);
    expect(draft.get()).toBe("for B");
    expect(draft.open("a", false, [])).toEqual(["p"]);
    expect(draft.get()).toBe("first\n\nquestion");
    expect(draft.putBack("draft-4", true, "new one", ["p"])).toEqual([]);
    draft.open("draft-5", true, ["p"]);
    expect(draft.get()).toBe("new one");
  });

  it("puts the refused first message of a new thread before what is typed in the next new thread", () => {
    const draft = new DraftText();
    draft.open("draft-1", true, []);
    draft.set("first idea");
    draft.set(""); // sent
    draft.open("draft-1", false, []);
    draft.open("draft-2", true, []);
    draft.set("second idea");
    expect(draft.putBack("draft-1", true, "first idea", ["p"])).toEqual(["p"]); // for the page to put back
    expect(draft.get()).toBe("first idea\n\nsecond idea");
    draft.set((typed) => `${typed}!`);
    expect([...stored]).toEqual([["chat.draft.new", "first idea\n\nsecond idea!"]]);
  });

  it("and before the kept text of another new thread, when its own thread is open again", () => {
    const draft = new DraftText();
    draft.open("draft-1", false, []); // its first message is sent
    draft.open("draft-2", true, []);
    draft.set("second idea");
    draft.open("draft-1", false, ["p2"]);
    expect(draft.putBack("draft-1", true, "first idea", ["p1"])).toEqual(["p1"]);
    expect(draft.open("draft-1", true, ["p1"])).toEqual(["p1", "p2"]); // it is a new thread again
    expect(draft.get()).toBe("first idea\n\nsecond idea");
    expect([...stored]).toEqual([["chat.draft.new", "first idea\n\nsecond idea"]]);
  });

  it.each([
    ["a saved chat", "a", false],
    ["another new thread", "draft-2", true],
  ])("takes along what was typed after it, when its thread was left for %s", (_next, chatId, isNew) => {
    const draft = new DraftText();
    draft.open("draft-1", true, []);
    draft.open("draft-1", false, []); // its first message is sent
    draft.set("and another question");
    draft.open(chatId, isNew, ["p2"]);
    // The thread is empty again and in no list: nothing opens it any more.
    const shown = draft.putBack("draft-1", true, "first idea", ["p1"]);
    expect(shown).toEqual(isNew ? ["p1", "p2"] : []);
    if (!isNew) {
      expect(draft.get()).toBe("");
      expect(draft.open("draft-2", true, [])).toEqual(["p1", "p2"]);
    }
    expect(draft.get()).toBe("first idea\n\nand another question");
    expect([...stored]).toEqual([["chat.draft.new", "first idea\n\nand another question"]]);
  });

  it("does not show a picture again that went with a message", () => {
    const draft = new DraftText();
    draft.open("draft-1", true, []);
    draft.open("a", false, ["p"]);
    expect(draft.open("draft-2", true, [])).toEqual(["p"]);
    draft.open("draft-2", false, []); // sent
    expect(draft.open("draft-3", true, [])).toEqual([]);
  });

  it("keeps nothing of a message that comes back after its chat was deleted", () => {
    const draft = new DraftText();
    for (const [chatId, isNew] of [["a", false], ["draft-1", true]] as const) {
      draft.open("b", false, []);
      draft.forget(chatId);
      expect(draft.putBack(chatId, isNew, "my private question", ["p"])).toEqual([]);
      expect(stored.size).toBe(0);
      expect(draft.open(chatId, isNew, [])).toEqual([]);
      expect(draft.get()).toBe("");
    }
  });

  it("puts a first message back into the composer while its chat is not open yet", () => {
    const draft = new DraftText();
    expect(draft.putBack("a", false, "question", ["p"])).toEqual(["p"]);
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
