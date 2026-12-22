/**
 * ST-11: typed words save themselves two seconds after the typing stops, when the page is hidden and when it closes.
 * One burst is one op; a late answer never touches newer typing; a conflict shows the latest and keeps the words.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("react-i18next", async (original) => ({ ...(await original<object>()), useTranslation: () => ({ t: (key: string) => key }) }));
const sent = vi.hoisted(() => [] as Array<{ path: string; init: RequestInit }>);
vi.mock("../../../../api", async (original) => ({
  ...(await original<object>()),
  apiFetch: async (path: string, init: RequestInit) => { sent.push({ path, init }); return {} as Response; },
}));

import { mountHook } from "../../__tests__/hookRunner";
import { createUnsavedTextStore, UnsavedTextContext } from "../../unsavedText";
import type { UseStoryboardResult } from "../../useStoryboard";
import { SAVE_PAUSE_MS, useTypedText, type TypedTextOptions } from "../useTypedText";

type Answer = "ok" | "ok, drawn later" | "failed" | { elsewhere: string };

/** A project with one text: ops wait until `answer` lets them land, or refuses them as a stale revision or a dead backend. */
function setUp(over: Partial<TypedTextOptions> = {}) {
  const store = createUnsavedTextStore();
  (UnsavedTextContext as unknown as { _currentValue: unknown })._currentValue = store;
  const project = { text: "old", revision: 7 };
  const ops: string[] = [];
  const waiting: Array<(how: Answer) => Promise<void>> = [];
  const story = {
    projectId: "p 1", get project() { return project; }, reload: vi.fn(async () => undefined),
    op: vi.fn((_name: string, args: { brief: string }) => {
      ops.push(args.brief);
      return new Promise<boolean>((resolve) => {
        waiting.push(async (how) => {
          if (how === "ok" || how === "ok, drawn later") project.text = args.brief;
          else if (how === "failed") store.lastFailure = "failed";
          else { project.text = how.elsewhere; store.lastFailure = "conflict"; }
          if (how !== "failed" && how !== "ok, drawn later") field.rerender();
          resolve(how === "ok" || how === "ok, drawn later");
          await vi.advanceTimersByTimeAsync(0);
          field.rerender();
        });
      });
    }),
  } as unknown as UseStoryboardResult;
  const field = mountHook(() => useTypedText({
    story, id: "overview:brief", value: project.text, op: (brief) => ["set_plan", { brief }], ...over,
  }));
  const type = async (text: string) => {
    field.now.field.onChange({ target: { value: text } } as never);
    await vi.advanceTimersByTimeAsync(0);
  };
  const elsewhere = async (text: string) => { project.text = text; field.rerender(); await vi.advanceTimersByTimeAsync(0); };
  const answer = (how: Answer = "ok") => waiting.shift()!(how);
  return { store, project, ops, story, field, type, elsewhere, answer, wait: (ms: number) => vi.advanceTimersByTimeAsync(ms) };
}

const page = { document: new EventTarget() as EventTarget & { visibilityState: string }, window: new EventTarget() };

beforeEach(() => {
  vi.useFakeTimers();
  sent.length = 0;
  page.document = Object.assign(new EventTarget(), { visibilityState: "visible" });
  page.window = new EventTarget();
  vi.stubGlobal("document", page.document);
  vi.stubGlobal("window", page.window);
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  (UnsavedTextContext as unknown as { _currentValue: unknown })._currentValue = null;
});

describe("a pause saves what was typed", () => {
  it("sends one op for a burst, two seconds after the last key, and leaving the field then sends nothing more", async () => {
    const at = setUp();
    for (const text of ["a", "a b", "a bee"]) {
      await at.type(text);
      await at.wait(SAVE_PAUSE_MS - 100);
    }
    expect(at.ops).toEqual([]);
    await at.wait(100);
    expect(at.ops).toEqual(["a bee"]);
    await at.answer();
    at.field.now.field.onBlur();
    await at.wait(SAVE_PAUSE_MS * 2);
    expect(at.ops).toEqual(["a bee"]);
    expect(at.field.now.text).toBe("a bee");
  });

  it("leaving the field saves at once, once", async () => {
    const at = setUp();
    await at.type("a bee");
    at.field.now.field.onBlur();
    expect(at.ops).toEqual(["a bee"]);
    await at.answer();
    await at.wait(SAVE_PAUSE_MS * 2);
    expect(at.ops).toHaveLength(1);
  });

  it("waits for an input method's word to be finished", async () => {
    const at = setUp();
    at.field.now.field.onCompositionStart();
    await at.type("はち");
    await at.wait(SAVE_PAUSE_MS * 3);
    expect(at.ops).toEqual([]);
    at.field.now.field.onCompositionEnd();
    await at.wait(SAVE_PAUSE_MS);
    expect(at.ops).toEqual(["はち"]);
  });

  it("a name is not saved on a pause, nor empty, and is trimmed when the field is left", async () => {
    const at = setUp({ clean: (text) => text.trim() || null, onPause: false });
    await at.type("Bees ");
    await at.wait(SAVE_PAUSE_MS * 2);
    expect(at.ops).toEqual([]);
    at.field.now.field.onBlur();
    await at.answer();
    expect(at.ops).toEqual(["Bees"]);
    expect(at.field.now.text).toBe("Bees");
    await at.type("  ");
    at.field.now.field.onBlur();
    await at.wait(0);
    expect(at.ops).toHaveLength(1);
    expect(at.field.now.text).toBe("Bees");
  });
});

describe("a save that lands late", () => {
  it("changes nothing in the field, and the newer words are saved after it", async () => {
    const at = setUp();
    await at.type("one");
    await at.wait(SAVE_PAUSE_MS);
    await at.type("one two");
    await at.answer(); // "one" lands while "one two" is on screen
    expect(at.field.now.text).toBe("one two");
    await at.wait(SAVE_PAUSE_MS);
    expect(at.ops).toEqual(["one", "one two"]);
    await at.answer();
    expect(at.field.now.text).toBe("one two");
    expect(at.store.get("overview:brief")).toBeNull();
  });

  it("holds the next save back until the first is answered", async () => {
    const at = setUp();
    await at.type("one");
    await at.wait(SAVE_PAUSE_MS);
    await at.type("one two");
    await at.wait(SAVE_PAUSE_MS);
    at.field.now.field.onBlur();
    expect(at.ops).toEqual(["one"]);
    await at.answer();
    expect(at.ops).toEqual(["one", "one two"]);
    expect(at.field.now.text).toBe("one two");
  });

  it("the first save's project may be drawn after the second save left", async () => {
    const at = setUp();
    await at.type("one");
    await at.wait(SAVE_PAUSE_MS);
    await at.type("one two");
    at.field.now.field.onBlur();
    await at.answer("ok, drawn later");
    expect(at.ops).toEqual(["one", "one two"]);
    expect(at.field.now.text).toBe("one two");
    await at.answer();
    expect(at.field.now.text).toBe("one two");
  });

  it("an Undo and a Redo show in the field", async () => {
    const at = setUp();
    await at.type("one");
    await at.wait(SAVE_PAUSE_MS);
    await at.answer();
    await at.elsewhere("old");
    expect(at.field.now.text).toBe("old");
    await at.elsewhere("one");
    expect(at.field.now.text).toBe("one");
    expect(at.ops).toEqual(["one"]);
  });
});

describe("a save that does not land", () => {
  it("another window was first: the field shows the latest and the words are kept", async () => {
    const at = setUp();
    await at.type("mine");
    await at.wait(SAVE_PAUSE_MS);
    await at.answer({ elsewhere: "theirs" });
    expect(at.field.now.text).toBe("theirs");
    expect(at.store.get("overview:brief")).toEqual({ text: "mine", kind: "conflict" });
  });

  it("with newer typing the field is left alone until it stops, and nothing overwrites the other window", async () => {
    const at = setUp();
    await at.type("mine");
    await at.wait(SAVE_PAUSE_MS);
    await at.type("mine and more");
    await at.answer({ elsewhere: "theirs" });
    expect(at.field.now.text).toBe("mine and more");
    expect(at.store.get("overview:brief")).toBeNull();
    await at.wait(SAVE_PAUSE_MS);
    expect(at.field.now.text).toBe("theirs");
    expect(at.store.get("overview:brief")).toEqual({ text: "mine and more", kind: "conflict" });
    expect(at.ops).toEqual(["mine"]);
  });

  it("text that changed elsewhere while someone types waits for the pause too", async () => {
    const at = setUp();
    await at.type("mine");
    await at.elsewhere("theirs");
    expect(at.field.now.text).toBe("mine");
    at.field.now.field.onBlur();
    await at.wait(0);
    expect(at.field.now.text).toBe("theirs");
    expect(at.store.get("overview:brief")).toEqual({ text: "mine", kind: "conflict" });
    expect(at.ops).toEqual([]);
  });

  it("the backend is away: the words stay in the field and it says so; the next save clears it", async () => {
    const at = setUp();
    await at.type("mine");
    await at.wait(SAVE_PAUSE_MS);
    await at.answer("failed");
    expect(at.field.now.text).toBe("mine");
    expect(at.store.get("overview:brief")).toEqual({ text: "mine", kind: "failed" });
    expect(at.field.now.notice).not.toBeNull();
    await at.type("mine again");
    await at.wait(SAVE_PAUSE_MS);
    await at.answer();
    expect(at.store.get("overview:brief")).toBeNull();
  });
});

describe("the page or the field goes away", () => {
  it("a hidden page saves at once", async () => {
    const at = setUp();
    await at.type("mine");
    page.document.dispatchEvent(new Event("visibilitychange")); // still visible
    expect(at.ops).toEqual([]);
    page.document.visibilityState = "hidden";
    page.document.dispatchEvent(new Event("visibilitychange"));
    expect(at.ops).toEqual(["mine"]);
  });

  it("a closing page sends the words with a request that outlives it, also when a save is still on its way", async () => {
    const at = setUp();
    page.window.dispatchEvent(new Event("pagehide"));
    expect(sent).toHaveLength(0); // nothing typed
    await at.type("mine");
    await at.wait(SAVE_PAUSE_MS);
    page.window.dispatchEvent(new Event("pagehide"));
    expect(sent).toHaveLength(1);
    expect(sent[0].path).toBe("/api/storyboard/projects/p%201/ops");
    expect(sent[0].init.keepalive).toBe(true);
    expect(JSON.parse(String(sent[0].init.body))).toEqual({ revision: 7, op: "set_plan", args: { brief: "mine" } });
  });

  it("a field that is taken away with words in it saves them", async () => {
    const at = setUp();
    await at.type("mine");
    at.field.unmount();
    expect(at.ops).toEqual(["mine"]);
    await at.answer();
    expect(at.store.get("overview:brief")).toBeNull();
  });
});
