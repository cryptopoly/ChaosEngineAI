/**
 * ST-11: typed words save themselves two seconds after the typing stops, when the field is left, when the page is
 * hidden and when it closes. What a person types stays in the field; text that changed elsewhere waits beside it; a
 * save refused because of another change is sent again; nothing typed lives only in the page.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
vi.mock("react-i18next", async (original) => ({ ...(await original<object>()), useTranslation: () => ({ t: (key: string) => key }) }));
const sent = vi.hoisted(() => [] as Array<{ path: string; init: RequestInit }>);
vi.mock("../../../../api", async (original) => ({
  ...(await original<object>()),
  // The page is gone before any answer.
  apiFetch: (path: string, init: RequestInit) => { sent.push({ path, init }); return new Promise(() => undefined); },
}));

import { mountHook } from "../../__tests__/hookRunner";
import { createTypedWords, fieldEdit, fieldText, newLineId, RETRY_MS, SAVE_PAUSE_MS, withLine } from "../../typedWords";
import type { UseStoryboardResult } from "../../useStoryboard";
import { useTypedText, type TypedTextOptions } from "../useTypedText";

/** What the backend does with a save: takes it, takes it without an answer, is away, or refuses it because of a change to another field or to this one. */
type Answer = "ok" | "lost" | "failed" | "other field" | { elsewhere: string } | { refused: string };
interface Project { name: string; revision: number; plan: { brief: string }; shots: never[] }

const kept = () => page.storage.get("chaosengine.studio.typedWords") ?? null;
/** What the storage holds of the brief, one record for each window that left words. */
const keptBriefs = () => Object.entries(JSON.parse(kept() ?? "{}")["p 1"] ?? {}).filter(([key]) => key.startsWith("overview:brief#")).map(([, words]) => words);

/** The backend's project, and Undo steps: every text it held, the newest last. */
function backend(text = "old") {
  return { text, revision: 7, held: [text], away: false };
}

/** One window with the brief's field open. Saves wait until `answer`; `stay: false` answers each by itself. */
function openWindow(server = backend(), over: Partial<TypedTextOptions> = {}) {
  const read = (): Project => ({ name: "Film", revision: server.revision, plan: { brief: server.text }, shots: [] });
  let project = read();
  const ops: string[] = [];
  const waiting: Array<(how: Answer) => Promise<void>> = [];
  let failure: { kind: "conflict" | "failed" | null; reason: string | null } = { kind: null, reason: null };
  const change = (text: string) => { server.text = text; server.revision += 1; server.held.push(text); };
  const draw = async () => {
    field?.rerender(); // a field's own effect comes before the page's
    typed.see(project as never);
    await vi.advanceTimersByTimeAsync(0);
  };
  const typed = createTypedWords({
    projectId: "p 1",
    failure: () => failure,
    read: async () => {
      if (server.away) return null;
      project = read();
      await draw();
      return project as never;
    },
    send: (build) => {
      const edit = build(project as never) as [string, { brief?: string; name?: string }] | null;
      if (!edit) return Promise.resolve(null);
      const text = String(edit[1].brief ?? edit[1].name);
      ops.push(text);
      return new Promise((resolve) => {
        waiting.push(async (how) => {
          const refused = typeof how === "object" && "refused" in how ? how.refused : null;
          failure = { kind: how === "ok" ? null : how === "failed" || how === "lost" || refused ? "failed" : "conflict", reason: refused };
          if (how === "other field") server.revision += 1;
          else if (typeof how === "object" && "elsewhere" in how) change(how.elsewhere);
          else if (how === "ok" || how === "lost") change(text);
          if (failure.kind !== "failed") project = read();
          resolve(how === "ok" ? project as never : null);
          await vi.advanceTimersByTimeAsync(0);
          await draw();
        });
      });
    },
  });
  const story = { projectId: "p 1", get project() { return project; }, reload: vi.fn(async () => undefined), typed } as unknown as UseStoryboardResult;
  const mount = () => mountHook(() => useTypedText({
    story, id: "overview:brief", value: project.plan.brief, ...over,
  }));
  let field: ReturnType<typeof mount> | null = mount();
  typed.see(project as never);
  return {
    server, ops, typed, waiting,
    get text() { return field!.now.text; },
    get notice() { return field!.now.notice as { props: Record<string, any> } | null; },
    get theirs() { return this.notice?.props.texts ?? []; },
    get field() { return field!.now.field; },
    put: (text: string) => field!.now.put(text),
    redraw: () => field!.rerender(),
    async type(text: string) {
      field!.now.field.onChange({ target: { value: text } } as never);
      await vi.advanceTimersByTimeAsync(0);
    },
    async leave() { field!.now.field.onBlur(); await vi.advanceTimersByTimeAsync(0); },
    /** Another window or the lead changes the text, and this window reads the project. */
    async elsewhere(text: string) { change(text); project = read(); await draw(); },
    async answer(how: Answer = "ok") {
      expect(waiting.length).toBeGreaterThan(0);
      await waiting.shift()!(how);
    },
    closeStep() { field!.unmount(); field = null; },
    openStep() { field = mount(); },
    wait: (ms: number) => vi.advanceTimersByTimeAsync(ms),
  };
}

const page = {
  document: new EventTarget() as EventTarget & { visibilityState: string }, window: new EventTarget(), storage: new Map<string, string>(),
};

beforeEach(() => {
  vi.useFakeTimers();
  sent.length = 0;
  page.document = Object.assign(new EventTarget(), { visibilityState: "visible" });
  page.window = new EventTarget();
  page.storage = new Map();
  vi.stubGlobal("document", page.document);
  vi.stubGlobal("window", page.window);
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => page.storage.get(key) ?? null,
    setItem: (key: string, value: string) => void page.storage.set(key, value),
    removeItem: (key: string) => void page.storage.delete(key),
  });
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("a pause saves what was typed", () => {
  it("sends one op for a burst, two seconds after the last key, and leaving the field then sends nothing more", async () => {
    const at = openWindow();
    for (const text of ["a", "a b", "a bee"]) {
      await at.type(text);
      await at.wait(SAVE_PAUSE_MS - 100);
    }
    expect(at.ops).toEqual([]);
    await at.wait(100);
    expect(at.ops).toEqual(["a bee"]);
    await at.answer();
    await at.leave();
    await at.wait(SAVE_PAUSE_MS * 2);
    expect(at.ops).toEqual(["a bee"]);
    expect(at.text).toBe("a bee");
  });

  it("leaving the field saves at once, once", async () => {
    const at = openWindow();
    await at.type("a bee");
    await at.leave();
    expect(at.ops).toEqual(["a bee"]);
    await at.answer();
    await at.wait(SAVE_PAUSE_MS * 2);
    expect(at.ops).toHaveLength(1);
  });

  it("waits for an input method's word to be finished", async () => {
    const at = openWindow();
    at.field.onCompositionStart();
    await at.type("はち");
    await at.wait(SAVE_PAUSE_MS * 3);
    expect(at.ops).toEqual([]);
    at.field.onCompositionEnd();
    await at.wait(SAVE_PAUSE_MS);
    expect(at.ops).toEqual(["はち"]);
  });

  it("a name is not saved on a pause, nor empty, and is trimmed when the field is left", async () => {
    const at = openWindow(backend(), { clean: (text) => text.trim() || null, onPause: false });
    await at.type("Bees ");
    await at.wait(SAVE_PAUSE_MS * 2);
    expect(at.ops).toEqual([]);
    await at.leave();
    await at.answer();
    expect(at.ops).toEqual(["Bees"]);
    expect(at.text).toBe("Bees");
    await at.type("  ");
    await at.leave();
    expect(at.ops).toHaveLength(1);
    expect(at.text).toBe("Bees");
  });
});

describe("a save that lands late", () => {
  it("changes nothing in the field, and the newer words are saved after it", async () => {
    const at = openWindow();
    await at.type("one");
    await at.wait(SAVE_PAUSE_MS);
    await at.type("one two");
    await at.answer(); // "one" lands while "one two" is on screen
    expect(at.text).toBe("one two");
    await at.wait(SAVE_PAUSE_MS);
    expect(at.ops).toEqual(["one", "one two"]);
    await at.answer();
    expect(at.text).toBe("one two");
    expect(at.notice).toBeNull();
  });

  it("holds the next save back until the first is answered", async () => {
    const at = openWindow();
    await at.type("one");
    await at.wait(SAVE_PAUSE_MS);
    await at.type("one two");
    await at.leave();
    expect(at.ops).toEqual(["one"]);
    await at.answer();
    expect(at.ops).toEqual(["one", "one two"]);
    expect(at.text).toBe("one two");
  });

  it("an Undo and a Redo show in the field", async () => {
    const at = openWindow();
    await at.type("one");
    await at.leave();
    await at.answer();
    await at.elsewhere("old");
    expect(at.text).toBe("old");
    await at.elsewhere("one");
    expect(at.text).toBe("one");
    expect(at.ops).toEqual(["one"]);
    expect(at.notice).toBeNull();
  });
});

describe("this text changed elsewhere", () => {
  it("while someone types: their words stay and are saved on top, and the other text waits with a way to use it", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.elsewhere("theirs");
    expect(at.text).toBe("mine");
    expect(at.theirs).toEqual(["theirs"]);
    await at.type("mine, and more");
    await at.wait(SAVE_PAUSE_MS);
    await at.answer();
    expect(at.text).toBe("mine, and more");
    expect(at.theirs).toEqual(["theirs"]); // the save does not clear it
    expect(at.server.held).toEqual(["old", "theirs", "mine, and more"]); // Undo has both
    at.notice!.props.onUse("theirs");
    await at.wait(0);
    await at.answer();
    expect(at.text).toBe("theirs");
    expect(at.notice).toBeNull();
    expect(at.server.held).toEqual(["old", "theirs", "mine, and more", "theirs"]);
  });

  it("known only from the refused save: the same", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.wait(SAVE_PAUSE_MS);
    await at.answer({ elsewhere: "theirs" });
    expect(at.text).toBe("mine");
    expect(at.theirs).toEqual(["theirs"]);
    await at.wait(RETRY_MS[0]);
    await at.answer();
    expect(at.server.held).toEqual(["old", "theirs", "mine"]);
    expect(at.text).toBe("mine");
    expect(at.theirs).toEqual(["theirs"]);
  });

  it("words that are saved are no longer the person's own: with the cursor still in the field the newer text shows", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.wait(SAVE_PAUSE_MS);
    await at.answer();
    await at.elsewhere("theirs");
    expect(at.text).toBe("theirs");
    expect(at.notice).toBeNull();
    await at.wait(SAVE_PAUSE_MS * 2);
    await at.leave();
    expect(at.ops).toEqual(["mine"]);
    expect(at.server.held).toEqual(["old", "mine", "theirs"]);
  });

  it("typing on in the newer text saves that, with nothing to choose", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.wait(SAVE_PAUSE_MS);
    await at.answer();
    await at.elsewhere("theirs");
    await at.type("theirs, and mine");
    await at.wait(SAVE_PAUSE_MS);
    await at.answer();
    expect(at.server.held).toEqual(["old", "mine", "theirs", "theirs, and mine"]);
    expect(at.notice).toBeNull();
  });

  it("a key typed over the older text before the newer one was read: both are there", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.wait(SAVE_PAUSE_MS);
    await at.answer();
    await at.type("mine, on");
    await at.elsewhere("theirs");
    expect(at.text).toBe("mine, on");
    expect(at.theirs).toEqual(["theirs"]);
  });

  it("the cursor stays by the same words when a newer text comes in under it", async () => {
    const at = openWindow(backend("a gate in fog"));
    const box = { value: "a gate in fog", selectionStart: 6, selectionEnd: 6, setSelectionRange(from: number, to: number) { this.selectionStart = from; this.selectionEnd = to; } };
    /** The browser: the new value is in the box with the cursor at its end when React hands the box over. */
    const show = async (text: string) => {
      const before = at.field.ref;
      await at.elsewhere(text);
      expect(at.text).toBe(text);
      box.value = text;
      box.setSelectionRange(text.length, text.length);
      before(null);
      at.field.ref(box as never);
    };
    at.field.ref(box as never);
    (page.document as unknown as { activeElement: unknown }).activeElement = box;
    at.redraw();
    await show("a gate in fog, at dawn");
    expect(box.selectionStart).toBe(6); // after "a gate"
    at.redraw();
    await show("a red gate in fog, at dawn");
    expect(box.selectionStart).toBe("a red gate".length);
    (page.document as unknown as { activeElement: unknown }).activeElement = null;
    at.redraw();
    await show("fog");
    expect(box.selectionStart).toBe(3); // not in the field: left alone
  });

  it("twice in a row: neither side is lost, the newest first", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.elsewhere("theirs 1");
    await at.wait(SAVE_PAUSE_MS);
    await at.answer({ elsewhere: "theirs 2" });
    await at.type("mine too");
    expect(at.text).toBe("mine too");
    expect(at.theirs).toEqual(["theirs 2", "theirs 1"]);
    await at.wait(SAVE_PAUSE_MS);
    while (at.waiting.length) await at.answer();
    await at.wait(SAVE_PAUSE_MS);
    while (at.waiting.length) await at.answer();
    expect(at.server.text).toBe("mine too");
    expect(at.server.held).toEqual(expect.arrayContaining(["theirs 1", "theirs 2"]));
    expect(at.theirs).toEqual(["theirs 2", "theirs 1"]);
  });

  it("taking the other text before one's own words were saved saves those first, so Undo has them", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.elsewhere("theirs");
    at.notice!.props.onUse("theirs");
    await at.wait(0);
    await at.answer();
    await at.answer();
    expect(at.server.held).toEqual(["old", "theirs", "mine", "theirs"]);
    expect(at.text).toBe("theirs");
  });

  it("Keep mine puts the other text away; so does writing the same words", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.elsewhere("theirs");
    at.notice!.props.onKeepMine();
    await at.wait(0);
    expect(at.notice).toBeNull();
    expect(at.text).toBe("mine");
    await at.elsewhere("mine");
    expect(at.notice).toBeNull();
  });

  it("a second change that replaces the person's saved words takes the first one's notice away", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.elsewhere("theirs");
    await at.wait(SAVE_PAUSE_MS);
    await at.answer();
    expect(at.theirs).toEqual(["theirs"]);
    await at.elsewhere("the newest");
    expect(at.text).toBe("the newest");
    expect(at.notice).toBeNull(); // "Use this text" would put the older text over the newest
    expect(at.ops).toEqual(["mine"]);
  });

  it("the other text waits while the person is on another step", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.elsewhere("theirs");
    at.closeStep();
    await at.answer();
    at.openStep();
    expect(at.text).toBe("mine");
    expect(at.theirs).toEqual(["theirs"]);
  });

  it("with nobody typing here it simply shows", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.leave();
    await at.answer();
    await at.elsewhere("theirs");
    expect(at.text).toBe("theirs");
    expect(at.notice).toBeNull();
    expect(at.ops).toEqual(["mine"]);
  });
});

describe("a save refused because something else in the project changed", () => {
  it("is sent again by itself, with growing pauses, and says nothing", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.wait(SAVE_PAUSE_MS);
    for (const pause of RETRY_MS.slice(0, 3)) {
      const before = at.ops.length;
      await at.answer("other field");
      expect(at.text).toBe("mine");
      expect(at.notice).toBeNull();
      await at.wait(pause - 1);
      expect(at.ops).toHaveLength(before);
      await at.wait(1);
      expect(at.ops).toHaveLength(before + 1);
    }
    await at.answer();
    expect(at.server.text).toBe("mine");
    expect(at.notice).toBeNull();
    expect(kept()).toBeNull();
  });

  it("goes on when the step was left meanwhile", async () => {
    const at = openWindow();
    await at.type("mine");
    at.closeStep();
    expect(at.ops).toEqual(["mine"]);
    await at.answer("other field");
    await at.wait(RETRY_MS[0]);
    await at.answer();
    expect(at.server.text).toBe("mine");
  });

  it("the next try sends the newest words", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.wait(SAVE_PAUSE_MS);
    await at.answer("failed");
    await at.answer("failed").catch(() => undefined);
    await at.type("mine again");
    await at.leave();
    await at.wait(RETRY_MS[RETRY_MS.length - 1]);
    await at.answer();
    expect(at.ops[at.ops.length - 1]).toBe("mine again");
    expect(at.server.held).toEqual(["old", "mine again"]);
  });
});

describe("the backend is away", () => {
  it("the words stay in the field, it says so and tries again; once it lands the note goes", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.wait(SAVE_PAUSE_MS);
    await at.answer("failed");
    expect(at.text).toBe("mine");
    expect(at.notice!.props.entry).toEqual({ text: "mine", kind: "failed" });
    await at.wait(RETRY_MS[0]);
    await at.answer();
    expect(at.notice).toBeNull();
    expect(at.server.text).toBe("mine");
  });

  it("after the last try the words wait, through a change of step, until the backend is back", async () => {
    const at = openWindow();
    await at.type("mine");
    at.closeStep();
    for (const pause of [...RETRY_MS, 0]) {
      await at.answer("failed");
      await at.wait(pause);
    }
    await at.wait(60_000);
    expect(at.waiting).toHaveLength(0);
    expect(keptBriefs()).toEqual([{ out: [{ text: "mine", over: "old" }], old: [] }]);
    at.openStep();
    expect(at.text).toBe("mine");
    expect(at.notice).not.toBeNull();
    at.typed.retry();
    await at.wait(0);
    await at.answer();
    expect(at.server.text).toBe("mine");
    expect(kept()).toBeNull();
  });

  it("a save the backend refuses says why, not that it did not answer", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.leave();
    await at.answer({ refused: "set_plan: brief: String should have at most 4000 characters" });
    expect(at.notice!.props.entry).toEqual({ text: "mine", kind: "failed", reason: "set_plan: brief: String should have at most 4000 characters" });
    await at.wait(RETRY_MS[0]);
    await at.answer("failed");
    expect(at.notice!.props.entry).toEqual({ text: "mine", kind: "failed" });
  });

  it("Discard my text shows the project's again", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.leave();
    for (const pause of [...RETRY_MS, 0]) {
      await at.answer("failed");
      await at.wait(pause);
    }
    at.notice!.props.onDismiss();
    await at.wait(60_000);
    expect(at.text).toBe("old");
    expect(at.notice).toBeNull();
    expect(at.waiting).toHaveLength(0);
    expect(kept()).toBeNull();
  });
});

describe("waiting for a save", () => {
  it("gives the project once everything typed is in it, and null when a try did not get through", async () => {
    const at = openWindow();
    await at.type("one");
    await at.wait(SAVE_PAUSE_MS);
    await at.type("one two");
    const answers: unknown[] = [];
    void at.typed.save("overview:brief").then((project) => answers.push(project?.plan?.brief ?? null));
    await at.answer("other field");
    expect(answers).toEqual([]);
    await at.wait(RETRY_MS[0]);
    while (at.waiting.length) await at.answer();
    expect(answers).toEqual(["one two"]);
    await at.type("three");
    void at.typed.save("overview:brief").then((project) => answers.push(project?.plan?.brief ?? null));
    await at.answer("failed");
    expect(answers).toEqual(["one two", null]);
    page.storage.clear();
    expect(await openWindow().typed.save("overview:brief")).not.toBeNull(); // nothing to save
  });
});

describe("what a field's id stands for", () => {
  const film = (styles: object[]) => ({
    name: "Film", plan: { brief: "Bees" }, shots: [{ id: "s1", title: "Hive" }],
    references: { characters: [{ id: "r1", name: "Ann" }], places: [], styles },
  }) as never;

  it("reads and edits the text it names; nothing once its shot or reference is gone", () => {
    for (const [id, text, edit] of [
      ["overview:name", "Film", ["edit_project", { name: "x" }]],
      ["overview:brief", "Bees", ["set_plan", { brief: "x" }]],
      ["shots:s1:title", "Hive", ["edit_shot", { shotId: "s1", title: "x" }]],
      ["refs:r1:name", "Ann", ["edit_reference", { refId: "r1", name: "x" }]],
      ["refs:r1:description", "", ["edit_reference", { refId: "r1", description: "x" }]],
    ] as const) {
      expect(fieldText(film([]), id)).toBe(text);
      expect(fieldEdit(film([]), id, "x")).toEqual(edit);
    }
    expect(fieldText(film([]), "shots:gone:title")).toBeNull();
    expect(fieldText(film([]), "refs:gone:name")).toBeNull();
  });

  it("a spoken line is who says it and its words; saving one leaves the shot's others as they are now", () => {
    const lines = [{ id: "l1", speaker: "r1", text: "Who is there?", clipId: "a1" }, { id: "l2", speaker: null, text: "Only me." }];
    const film = {
      name: "Film", plan: { brief: "" }, shots: [{ id: "s1", lines }, { id: "s2" }], export: { endText: "Bees" },
      references: { characters: [{ id: "r1", name: "Ann" }], places: [], styles: [] },
    } as never;
    const one = { id: "l1", speaker: "r1", text: "Who is there?" };
    const two = { id: "l2", speaker: null, text: "Only me." };
    expect(fieldText(film, "lines:s1:l1")).toBe("r1\nWho is there?");
    expect(fieldText(film, "lines:s1:l2")).toBe("\nOnly me.");
    expect(fieldText(film, "lines:s1:new")).toBe("");
    expect(fieldText(film, "lines:gone:l1")).toBeNull();
    expect(fieldEdit(film, "lines:s1:l2", "r1\nJust me.")).toEqual(["set_lines", { shotId: "s1", lines: [one, { id: "l2", speaker: "r1", text: "Just me." }] }]);
    expect(fieldEdit(film, "lines:s1:new", "\nThe door opened.")).toEqual(["set_lines", { shotId: "s1", lines: [one, two, { id: "new", speaker: null, text: "The door opened." }] }]);
    expect(fieldEdit(film, "lines:s2:new", "gone\nHello.")).toEqual(["set_lines", { shotId: "s2", lines: [{ id: "new", speaker: null, text: "Hello." }] }]); // no longer in the cast
    expect(fieldEdit(film, "lines:s1:l1", "")).toEqual(["set_lines", { shotId: "s1", lines: [two] }]);
    expect(fieldText(film, "export:endText")).toBe("Bees");
    expect(fieldEdit(film, "export:endText", "The Hive")).toEqual(["edit_project", { export: { endText: "The Hive" } }]);
  });

  it("a line added earlier goes before the ones added after it, though its save lands later", () => {
    const ids = (lines: Array<{ id: string }>) => lines.map((line) => line.id);
    const had = [{ id: "l_9f" }, { id: "new_mb0002_x" }];
    expect(ids(withLine(had, { id: "new_mb0001_z" }))).toEqual(["l_9f", "new_mb0001_z", "new_mb0002_x"]);
    expect(ids(withLine(had, { id: "new_mb0003_a" }))).toEqual(["l_9f", "new_mb0002_x", "new_mb0003_a"]);
    expect(newLineId()).toMatch(/^new_[a-z0-9]+_[a-z0-9]+$/);
  });

  it("the style's words make the style when the film has none, and edit the one that is there", () => {
    expect(fieldText(film([]), "style:words")).toBe("");
    expect(fieldEdit(film([]), "style:words", "wood")).toEqual(["add_reference", { kind: "style", name: "", description: "wood" }]);
    expect(fieldText(film([{ id: "r9", description: "clay" }]), "style:words")).toBe("clay");
    expect(fieldEdit(film([{ id: "r9" }]), "style:words", "wood")).toEqual(["edit_reference", { refId: "r9", description: "wood" }]);
  });
});

describe("the page goes away", () => {
  it("a hidden page saves at once", async () => {
    const at = openWindow();
    await at.type("mine");
    page.document.dispatchEvent(new Event("visibilitychange")); // still visible
    expect(at.ops).toEqual([]);
    page.document.visibilityState = "hidden";
    page.document.dispatchEvent(new Event("visibilitychange"));
    expect(at.ops).toEqual(["mine"]);
  });

  it("a closing page sends the words with a request that outlives it, also when a save is still on its way", async () => {
    const at = openWindow();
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

  it("words that did not get out with it are saved when the project opens again", async () => {
    const at = openWindow();
    await at.type("mine");
    page.window.dispatchEvent(new Event("pagehide")); // and that request never arrives
    const next = openWindow(at.server);
    await next.wait(0);
    expect(next.text).toBe("mine");
    expect(next.ops).toEqual(["mine"]);
    await next.answer();
    expect(next.server.text).toBe("mine");
    expect(next.notice).toBeNull();
    expect(kept()).toBeNull();
  });

  it("the text changed since: it stays, nothing is written, and the words are offered until the person decides", async () => {
    const at = openWindow();
    await at.type("mine");
    page.window.dispatchEvent(new Event("pagehide"));
    Object.assign(at.server, { text: "theirs", revision: 9 });
    let next = openWindow(at.server);
    for (const _again of [1, 2]) { // also after a second reload
      await next.wait(60_000);
      expect(next.ops).toEqual([]);
      expect(next.text).toBe("theirs");
      expect(next.notice!.props.entry).toEqual({ text: "mine", kind: "changed" });
      expect(next.notice!.props.now).toBe("theirs");
      next = openWindow(at.server);
    }
    // New words are saved; the offer stays.
    await next.type("theirs too");
    await next.leave();
    await next.answer();
    expect(next.notice!.props.entry.text).toBe("mine");
    expect(keptBriefs()).toEqual([{ out: [], old: ["mine"] }]);
    next.notice!.props.onPutBack();
    await next.wait(0);
    await next.answer();
    expect(next.server.text).toBe("mine");
    expect(next.notice).toBeNull();
    expect(kept()).toBeNull();
  });

  it("the text changed elsewhere while the save kept failing: also offered, though this page had read it", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.leave();
    await at.answer("failed");
    await at.elsewhere("theirs");
    page.window.dispatchEvent(new Event("pagehide"));
    const next = openWindow(at.server);
    await next.wait(60_000);
    expect(next.ops).toEqual([]);
    expect(next.text).toBe("theirs");
    expect(next.notice!.props.entry).toEqual({ text: "mine", kind: "changed" });
  });

  it("an earlier save of one's own that landed as the page went is no change: the words after it are saved", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.wait(SAVE_PAUSE_MS); // on its way
    await at.type("mine, on");
    page.window.dispatchEvent(new Event("pagehide"));
    Object.assign(at.server, { text: "mine", revision: at.server.revision + 1 });
    const next = openWindow(at.server);
    await next.wait(0);
    await next.answer();
    expect(next.server.text).toBe("mine, on");
    expect(next.notice).toBeNull();
    expect(kept()).toBeNull();
  });

  it("Keep the latest gives the words up", async () => {
    const at = openWindow();
    await at.type("mine");
    page.window.dispatchEvent(new Event("pagehide"));
    Object.assign(at.server, { text: "theirs", revision: 9 });
    const next = openWindow(at.server);
    await next.wait(0);
    next.notice!.props.onDismiss();
    await next.wait(0);
    expect(next.notice).toBeNull();
    expect(next.text).toBe("theirs");
    expect(next.ops).toEqual([]);
    expect(kept()).toBeNull();
  });

  it("a change that comes before a gone page's words could be saved stays too, and the words are offered", async () => {
    const at = openWindow();
    await at.type("mine");
    page.window.dispatchEvent(new Event("pagehide"));
    for (const goesOn of [false, true]) {
      const next = openWindow({ ...at.server, held: [...at.server.held] });
      await next.wait(0);
      await next.answer("failed"); // the backend is still away
      if (goesOn) await next.type("mine, on"); // then they are this person's words
      await next.elsewhere("theirs");
      await next.leave();
      await next.wait(RETRY_MS[0]);
      while (next.waiting.length) await next.answer();
      expect(next.server.text).toBe(goesOn ? "mine, on" : "theirs");
      expect(next.text).toBe(next.server.text);
      if (goesOn) expect(next.theirs).toEqual(["theirs"]);
      else expect(next.notice!.props.entry).toEqual({ text: "mine", kind: "changed" });
      page.storage.set("chaosengine.studio.typedWords", JSON.stringify({ "p 1": { "overview:brief#w1": { out: [{ text: "mine", over: "old" }], old: [] } } }));
    }
  });

  it("words given up while an earlier save is on its way: that one does not go over a newer text", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.leave();
    await at.answer("failed");
    await at.wait(RETRY_MS[0]); // sent again
    await at.type("mine, on");
    at.notice!.props.onDismiss();
    await at.answer({ elsewhere: "theirs" });
    await at.wait(60_000);
    while (at.waiting.length) await at.answer();
    expect(at.server.text).toBe("theirs");
    expect(at.text).toBe("theirs");
    expect(at.notice).toBeNull();
    expect(kept()).toBeNull();
  });

  /** "mine" was refused, is on its way again, and is given up. */
  async function discardedOnItsWay() {
    const at = openWindow();
    await at.type("mine");
    await at.leave();
    await at.answer("failed");
    await at.wait(RETRY_MS[0]);
    expect(at.waiting).toHaveLength(1);
    at.notice!.props.onDismiss();
    await at.wait(0);
    expect(at.text).toBe("old");
    expect(at.notice).toBeNull();
    return at;
  }

  it.each<[string, Answer, string[]]>([
    ["lands after all: the project's text is put back over it", "ok", ["old", "mine", "old"]],
    ["is refused, since the try before it had landed: put back too", { elsewhere: "mine" }, ["old", "mine", "old"]],
    ["is refused because of another change: it is not sent again", "other field", ["old"]],
    ["gets no answer: it is not sent again", "failed", ["old"]],
    ["lands without an answer: put back too", "lost", ["old", "mine", "old"]],
  ])("words given up while their own save is on its way, and it %s", async (_what, how, held) => {
    const at = await discardedOnItsWay();
    await at.answer(how);
    await at.leave();
    for (let i = 0; i < 5; i += 1) {
      while (at.waiting.length) await at.answer();
      await at.wait(20_000);
    }
    expect(at.server.held).toEqual(held);
    expect(at.text).toBe("old");
    expect(at.notice).toBeNull();
    expect(kept()).toBeNull();
  });

  it("words given up on their way: a text from elsewhere simply shows, with no word of theirs in the field", async () => {
    const at = await discardedOnItsWay();
    await at.elsewhere("theirs");
    await at.leave(); // the newer text is what the field holds now: no words to save
    expect(at.text).toBe("theirs");
    expect(at.notice).toBeNull();
    await at.answer("other field");
    await at.wait(60_000);
    expect(at.text).toBe("theirs");
    expect(at.server.held).toEqual(["old", "theirs"]);
    expect(kept()).toBeNull();
  });

  it("words given up on their way land, and a text from elsewhere comes before the project's is put back: it stays, and nothing is offered", async () => {
    const at = await discardedOnItsWay();
    await at.answer();
    expect(at.ops[at.ops.length - 1]).toBe("old");
    await at.answer({ elsewhere: "theirs" });
    expect(at.text).toBe("theirs");
    expect(at.notice).toBeNull();
    await at.wait(60_000);
    expect(at.server.held).toEqual(["old", "mine", "theirs"]);
    expect(at.text).toBe("theirs");
    expect(at.notice).toBeNull();
    expect(kept()).toBeNull();
  });

  /** Answers what is out, until the storage and the requests are quiet. */
  async function quiet(at: ReturnType<typeof openWindow>) {
    for (let i = 0; i < 6; i += 1) {
      while (at.waiting.length) await at.answer();
      await at.wait(20_000);
    }
  }

  it.each<[string, Answer[], string[]]>([
    ["between two tries, and the last had landed", ["lost"], ["old", "mine", "old"]],
    ["between two tries, and none had landed", ["failed"], ["old"]],
    ["after the last try, which had landed", ["failed", "failed", "failed", "failed", "failed", "lost"], ["old", "mine", "old"]],
  ])("words given up %s: the backend is asked, and the text before them comes back", async (_when, answers, held) => {
    const at = openWindow();
    await at.type("mine");
    await at.leave();
    for (const [i, how] of answers.entries()) {
      if (i > 0) await at.wait(RETRY_MS[i - 1]);
      await at.answer(how);
    }
    const sent = at.ops.length;
    at.notice!.props.onDismiss();
    await at.wait(0);
    expect(at.text).toBe("old");
    expect(at.notice).toBeNull();
    await quiet(at);
    expect(at.server.held).toEqual(held);
    expect(at.ops.slice(sent)).toEqual(held.slice(2));
    expect(at.text).toBe("old");
    expect(at.notice).toBeNull();
    expect(kept()).toBeNull();
  });

  it("words given up while the backend is away are looked for once it is back, also by the next page", async () => {
    for (const reloaded of [false, true]) {
      const at = openWindow();
      await at.type("mine");
      await at.leave();
      await at.answer("lost");
      at.server.away = true;
      at.notice!.props.onDismiss();
      await at.wait(60_000);
      expect(at.text).toBe("old");
      expect(at.notice).toBeNull();
      expect(at.waiting).toHaveLength(0);
      const server = reloaded ? { ...at.server, away: false } : at.server; // the first page sees nothing of it any more
      server.away = false;
      const next = reloaded ? openWindow(server) : at;
      next.typed.retry();
      await quiet(next);
      expect(server.held).toEqual(["old", "mine", "old"]);
      expect(next.text).toBe("old");
      expect(next.notice).toBeNull();
      expect(kept()).toBeNull();
    }
  });

  it("a newer text from elsewhere, while words given up are looked for: it is the field's, and so is the next one", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.leave();
    await at.answer("failed");
    at.server.away = true;
    at.notice!.props.onDismiss();
    await at.wait(0);
    const sent = at.ops.length;
    const saved = at.typed.save("overview:brief"); // the person asked for something that needs the brief saved
    for (const text of ["theirs", "theirs too"]) {
      await at.elsewhere(text);
      expect(at.text).toBe(text);
      expect(at.notice).toBeNull();
    }
    await at.leave();
    expect(await saved).toMatchObject({ plan: { brief: "theirs" } });
    at.server.away = false;
    await quiet(at);
    expect(at.ops).toHaveLength(sent);
    expect(at.server.held).toEqual(["old", "theirs", "theirs too"]);
    expect(at.text).toBe("theirs too");
    expect(kept()).toBeNull();
  });

  it("words given up after more was typed: an earlier try of them that landed is undone too, and is not shown as another's text", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.leave();
    await at.answer("lost");
    await at.type("mine, on");
    await at.leave();
    await at.wait(RETRY_MS[0]);
    await at.answer("other field"); // refused: the project is read, and holds the first try
    expect(at.text).toBe("mine, on");
    expect(at.theirs).toEqual([]);
    at.notice!.props.onDismiss();
    await quiet(at);
    expect(at.server.text).toBe("old");
    expect(at.text).toBe("old");
    expect(kept()).toBeNull();
  });

  it("the text put back goes over the words given up, and over no other: typing on, or not", async () => {
    for (const typed of [null, "new"]) {
      const at = await discardedOnItsWay();
      await at.answer(); // landed: the text before is on its way back
      expect(at.ops[at.ops.length - 1]).toBe("old");
      if (typed) await at.type(typed);
      await at.answer({ elsewhere: "theirs" });
      await at.wait(RETRY_MS[0]);
      expect(at.waiting).toHaveLength(0);
      expect(at.text).toBe(typed ?? "theirs");
      expect(at.theirs).toEqual(typed ? ["theirs"] : []);
      await quiet(at);
      expect(at.server.held).toEqual(["old", "mine", "theirs", ...(typed ? [typed] : [])]);
    }
  });

  it("the text that is put back is never offered as the person's own words, when the page goes before it is in", async () => {
    const at = await discardedOnItsWay();
    await at.answer();
    expect(keptBriefs()).toHaveLength(1);
    at.closeStep();
    const next = openWindow(backend("theirs"));
    await quiet(next);
    expect(next.ops).toEqual([]);
    expect(next.text).toBe("theirs");
    expect(next.notice).toBeNull();
    expect(kept()).toBeNull();
  });

  it("words given up on their way land as the page goes: the next one puts the project's text back, or leaves a newer one", async () => {
    const at = await discardedOnItsWay();
    at.closeStep();
    const storage = new Map(page.storage);
    const landed = backend("mine");
    const next = openWindow(landed);
    await next.wait(0);
    await next.answer();
    expect(landed.held).toEqual(["mine", "old"]);
    expect(kept()).toBeNull();
    for (const text of ["old", "theirs"]) {
      page.storage = new Map(storage);
      const other = openWindow(backend(text));
      await other.wait(60_000);
      expect(other.ops).toEqual([]);
      expect(other.text).toBe(text);
      expect(other.notice).toBeNull();
      expect(kept()).toBeNull();
    }
  });

  it("typing on after giving words up on their way: the new words are saved, also when they are the same", async () => {
    for (const [text, how] of [["new", "ok"], ["new", "other field"], ["mine", "ok"], ["mine", "other field"]] as const) {
      const at = await discardedOnItsWay();
      await at.type(text);
      await at.leave();
      await at.answer(how);
      for (let i = 0; i < 5; i += 1) {
        while (at.waiting.length) await at.answer();
        await at.wait(20_000);
      }
      expect(at.server.text).toBe(text);
      expect(at.text).toBe(text);
      expect(kept()).toBeNull();
    }
  });

  it("words offered are put back while other text waits: that text still waits, since it is in neither", async () => {
    const at = openWindow();
    await at.type("mine");
    page.window.dispatchEvent(new Event("pagehide"));
    const next = openWindow({ ...backend("theirs"), revision: 9 });
    await next.wait(0);
    await next.type("theirs, and more");
    await next.elsewhere("another");
    expect(next.notice!.props.entry).toEqual({ text: "mine", kind: "changed" });
    next.notice!.props.onPutBack();
    await next.wait(0);
    expect(next.text).toBe("mine");
    expect(next.theirs).toEqual(["another"]);
  });

  it("words offered stay offered when more is typed and that save lands as the page goes", async () => {
    const at = openWindow();
    await at.type("mine");
    page.window.dispatchEvent(new Event("pagehide"));
    Object.assign(at.server, { text: "theirs", revision: 9 });
    const next = openWindow(at.server);
    await next.type("theirs, and more");
    await next.leave();
    Object.assign(at.server, { text: "theirs, and more", revision: 10 }); // it landed; the answer came too late
    const last = openWindow(at.server);
    await last.wait(60_000);
    expect(last.ops).toEqual([]);
    expect(last.text).toBe("theirs, and more");
    expect(last.notice!.props.entry).toEqual({ text: "mine", kind: "changed" });
  });

  it("two pages that are gone left words: both are offered, one after the other", async () => {
    const [one, two] = [openWindow(), openWindow()];
    await one.type("one");
    await two.type("two");
    for (const at of [one, two]) at.typed.closing("overview:brief", () => undefined);
    const next = openWindow({ ...backend("theirs"), revision: 9 });
    await next.wait(0);
    expect(next.notice!.props.entry.text).toBe("two");
    next.notice!.props.onDismiss();
    await next.wait(0);
    expect(next.notice!.props.entry.text).toBe("one");
    expect(keptBriefs()).toEqual([{ out: [], old: ["one"] }]);
    next.notice!.props.onPutBack();
    await next.wait(0);
    await next.answer();
    expect(next.server.text).toBe("one");
    expect(next.notice).toBeNull();
    expect(kept()).toBeNull();
  });

  it("a window that leaves its field leaves the words another, closed window kept", async () => {
    const [one, two] = [openWindow(), openWindow()];
    await two.type("two");
    two.typed.closing("overview:brief", () => undefined); // closed, and its last request never arrives
    await one.type("one");
    await one.leave();
    await one.answer();
    one.closeStep();
    const next = openWindow(one.server);
    await next.wait(60_000);
    expect(next.text).toBe("one");
    expect(next.notice!.props.entry).toEqual({ text: "two", kind: "changed" });
  });

  it("Use this text, and the page goes before anything was saved: the person's own words are saved first, so Undo has them", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.elsewhere("theirs");
    at.notice!.props.onUse("theirs");
    page.window.dispatchEvent(new Event("pagehide"));
    const next = openWindow(at.server);
    await next.wait(0);
    await next.answer();
    await next.answer();
    expect(next.server.held).toEqual(["old", "theirs", "mine", "theirs"]);
    expect(next.text).toBe("theirs");
    expect(kept()).toBeNull();
  });

  it("Put it back over unsaved words, and only that one arrived as the page went: the unsaved words are offered", async () => {
    page.storage.set("chaosengine.studio.typedWords", JSON.stringify({ "p 1": { "overview:brief#w1": { out: [], old: ["earlier"] } } }));
    const at = openWindow();
    await at.type("mine");
    at.notice!.props.onPutBack();
    page.window.dispatchEvent(new Event("pagehide"));
    Object.assign(at.server, { text: "earlier", revision: 8 });
    const next = openWindow(at.server);
    await next.wait(60_000);
    expect(next.ops).toEqual([]);
    expect(next.notice!.props.entry).toEqual({ text: "mine", kind: "changed" });
  });

  it("words typed over others that were not saved yet are still over the text the project has", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.leave();
    await at.answer("failed"); // waits to be sent again
    await at.type("mine, on");
    await at.leave();
    page.window.dispatchEvent(new Event("pagehide"));
    const next = openWindow(at.server);
    await next.wait(0);
    await next.answer();
    expect(next.ops).toEqual(["mine, on"]);
    expect(next.server.held).toEqual(["old", "mine, on"]);
    expect(next.notice).toBeNull();
  });

  describe("a shot removed elsewhere while its words are typed", () => {
    const film = (revision: number, ...shots: object[]) => ({ revision, shots, references: { characters: [] } }) as never;
    const saver = () => {
      const send = vi.fn(async (build: (at: never) => unknown) => { build(now); return null; });
      const typed = createTypedWords({ projectId: "p", send: send as never, failure: () => ({ kind: "failed", reason: null }), read: async () => null });
      const sent = () => send.mock.results.length;
      return { typed, send, sent };
    };
    const id = "shots:s1:title";
    let now: never;

    it("its words are sent once an Undo brings it back", async () => {
      const edits: unknown[] = [];
      now = film(1, { id: "s1", title: "Gate" });
      const typed = createTypedWords({
        projectId: "p", failure: () => ({ kind: null, reason: null }), read: async () => now,
        send: async (build) => { const edit = build(now); if (edit) edits.push(edit); return edit ? now : null; },
      });
      typed.attach(id, "Gate", {});
      typed.see(now);
      typed.type(id, "Gate in fog");
      typed.see(now = film(2));
      typed.leave(id);
      await vi.advanceTimersByTimeAsync(60_000);
      expect(edits).toEqual([]);
      typed.see(now = film(3, { id: "s1", title: "Gate" }));
      await vi.advanceTimersByTimeAsync(0);
      expect(edits).toEqual([["edit_shot", { shotId: "s1", title: "Gate in fog" }]]);
      // Also when it comes back with other words.
      typed.type(id, "Gate at dawn");
      typed.see(now = film(4));
      typed.leave(id);
      await vi.advanceTimersByTimeAsync(0);
      typed.see(now = film(5, { id: "s1", title: "Door" }));
      await vi.advanceTimersByTimeAsync(0);
      expect(edits[1]).toEqual(["edit_shot", { shotId: "s1", title: "Gate at dawn" }]);
      expect(typed.read(id)?.theirs).toEqual(["Door"]);
    });

    it("also when the page was loaded again in between", async () => {
      now = film(1, { id: "s1", title: "Gate" });
      const first = saver();
      first.typed.attach(id, "Gate", {});
      first.typed.see(now);
      first.typed.type(id, "Gate in fog");
      first.typed.see(now = film(2));
      first.typed.closing(id, () => undefined);
      const next = saver();
      next.typed.see(now);
      await vi.advanceTimersByTimeAsync(60_000);
      expect(next.sent()).toBe(0);
      expect(kept()).toContain("Gate in fog");
      const again = { send: next.send as never, failure: () => ({ kind: null, reason: null }), read: async () => now }; // left for the list, and opened again
      next.typed.see(now, again);
      next.typed.see(now = film(3, { id: "s1", title: "Gate" }), again);
      expect(next.sent()).toBe(1);
      expect(next.typed.read(id)).toMatchObject({ text: "Gate in fog", old: null });
    });
  });

  it("a line removed elsewhere is offered, not put back", () => {
    page.storage.set("chaosengine.studio.typedWords", JSON.stringify({ p: { "lines:s1:l1#w1": { out: [{ text: "r1\nIs it back?", over: "r1\nIs it" }], old: [] } } }));
    const send = vi.fn(async () => null);
    const typed = createTypedWords({ projectId: "p", send, failure: () => ({ kind: null, reason: null }), read: async () => null });
    typed.see({ revision: 1, shots: [{ id: "s1", lines: [] }], references: { characters: [] } } as never);
    expect(send).not.toHaveBeenCalled();
    expect(typed.read("lines:s1:l1")).toMatchObject({ text: "", old: "r1\nIs it back?" });
    expect(typed.unsaved("lines:s1:")).toBe(JSON.stringify([["l1", ""]]));
  });

  it("a deleted project's words leave the storage, and stay out", async () => {
    const at = openWindow();
    await at.type("mine");
    await at.leave();
    await at.answer("failed");
    expect(kept()).not.toBeNull();
    at.typed.forget();
    expect(kept()).toBeNull();
    await at.wait(60_000);
    expect(at.ops).toHaveLength(1);
    expect(kept()).toBeNull();
  });

  it("words that arrived after all are not sent twice", async () => {
    const at = openWindow();
    await at.type("mine");
    page.window.dispatchEvent(new Event("pagehide"));
    Object.assign(at.server, { text: "mine", revision: 8 });
    const next = openWindow(at.server);
    await next.wait(0);
    expect(next.ops).toEqual([]);
    expect(next.text).toBe("mine");
    expect(kept()).toBeNull();
  });
});
