/** Typed words and the project they belong to (ST-11): why a save was refused, and nothing kept once it is deleted. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ReactElement, ReactNode } from "react";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn(), isTauri: vi.fn(() => false) }));
const api = vi.hoisted(() => ({ getStoryboardProject: vi.fn(), runStoryboardOp: vi.fn(), deleteStoryboardProject: vi.fn(async () => undefined) }));
vi.mock("../../../api", async (original) => ({ ...(await original<object>()), ...api }));
const card = { id: "p1", name: "Film", project: { id: "p1", name: "Film", revision: 3, batches: [], shots: [] } };
vi.mock("../useStoryboardProjects", () => ({ useStoryboardProjects: () => ({ cards: [card], loading: false, error: null, refresh: async () => undefined }) }));

import { StoryboardApiError, StoryboardRevisionConflict } from "../../../api";
import { ConfirmDialog } from "../ConfirmDialog";
import { ProjectCard } from "../ProjectCard";
import { ProjectListTab } from "../ProjectListTab";
import { forgetWords } from "../typedWords";
import { useStoryboard } from "../useStoryboard";
import { mountHook } from "./hookRunner";

const storage = new Map<string, string>();
const TYPED = "chaosengine.studio.typedWords";
const UNSAVED = "chaosengine.studio.unsavedText";
const payload = (revision: number, brief: string) =>
  ({ project: { id: "p1", name: "Film", revision, batches: [], shots: [], plan: { brief } }, timeline: { total: 0 }, guide: null });
const flush = () => vi.advanceTimersByTimeAsync(10);

beforeEach(() => {
  vi.useFakeTimers();
  vi.clearAllMocks();
  storage.clear();
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => storage.get(key) ?? null, setItem: (key: string, value: string) => void storage.set(key, value),
    removeItem: (key: string) => void storage.delete(key),
  });
  for (const id of ["p1", "p2"]) forgetWords(id); // the window's savers outlive a page
  for (const key of [TYPED, UNSAVED]) storage.set(key, JSON.stringify({ p3: { "lyrics": { text: "other project" } } }));
  api.getStoryboardProject.mockResolvedValue(payload(5, "old"));
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

async function typeBrief(text: string, refusal: Error) {
  api.runStoryboardOp.mockRejectedValue(refusal);
  const hook = mountHook(() => useStoryboard(true, "p1"));
  await flush();
  const { typed } = hook.now;
  typed!.attach("overview:brief", "old", {});
  typed!.type("overview:brief", text);
  typed!.leave("overview:brief");
  await flush();
  return { hook, typed: typed! };
}

describe("typed words of a project", () => {
  it("a refused save says why, in the backend's words", async () => {
    const { hook, typed } = await typeBrief("mine", new StoryboardApiError("The brief must be at most 8000 characters.", 422));
    expect(typed.read("overview:brief")).toMatchObject({ text: "mine", failed: true, reason: "The brief must be at most 8000 characters." });
    expect(storage.get(TYPED)).toContain("mine");
    hook.unmount();
  });

  it("no words are kept or sent once the project is gone", async () => {
    const { hook, typed } = await typeBrief("mine", new Error("no answer"));
    expect(storage.get(TYPED)).toContain("mine");
    api.getStoryboardProject.mockRejectedValue(new StoryboardApiError("Not found", 404)); // deleted in another window
    await hook.now.reload();
    await flush();
    expect(hook.now.notFound).toBe(true);
    expect(JSON.parse(storage.get(TYPED)!)).not.toHaveProperty("p1");
    const sent = api.runStoryboardOp.mock.calls.length;
    typed.retry();
    await vi.advanceTimersByTimeAsync(60_000);
    expect(api.runStoryboardOp.mock.calls.length).toBe(sent);
    hook.unmount();
  });

  it("deleting a project in the list takes its words along, and leaves the other projects'", async () => {
    for (const key of [TYPED, UNSAVED]) storage.set(key, JSON.stringify({ ...JSON.parse(storage.get(key)!), p1: { "lyrics": { text: "mine" } } }));
    vi.stubGlobal("document", Object.assign(new EventTarget(), { querySelector: () => null }));
    vi.stubGlobal("requestAnimationFrame", () => 0);
    const list = mountHook(() => ProjectListTab({ backendOnline: true, onOpenProject: () => undefined }));
    find(list.now, ProjectCard).onDelete();
    await flush();
    find(list.now, ConfirmDialog).onConfirm();
    await flush();
    expect(api.deleteStoryboardProject).toHaveBeenCalledWith("p1", 3);
    for (const key of [TYPED, UNSAVED]) expect(Object.keys(JSON.parse(storage.get(key)!))).toEqual(["p3"]);
    list.unmount();
  });
});

describe("a project left for the list and opened again in the same window", () => {
  const BRIEF = "overview:brief";
  const kept = () => JSON.parse(storage.get(TYPED)!) as Record<string, unknown>;
  const wait = (ms: number) => vi.advanceTimersByTimeAsync(ms);
  type Hook = ReturnType<typeof page>;
  const page = (id = "p1") => mountHook(() => useStoryboard(true, id));

  /**
   * The backend's projects. A save is refused when it comes from an older revision. `answers`: what the next saves get,
   * and after how long; "none" takes the save and never answers, "away" does not take it either.
   */
  function backend() {
    const made = (id: string) => ({ id, brief: "old", revision: 5, saves: [] as string[] });
    const all: Record<string, ReturnType<typeof made>> = { p1: made("p1"), p2: made("p2") };
    const answers: Array<[how: "ok" | "none" | "away", ms: number]> = [];
    const got = (id: string) => {
      const one = payload(all[id].revision, all[id].brief);
      return { ...one, project: { ...one.project, id } };
    };
    api.getStoryboardProject.mockImplementation(async (id: string) => {
      if (!all[id]) throw new StoryboardApiError("Not found", 404);
      return got(id);
    });
    api.runStoryboardOp.mockImplementation(async (id: string, revision: number, _op: string, { brief }: { brief: string }) => {
      const [how, ms] = answers.shift() ?? ["ok", 0];
      const at = all[id];
      const save = () => {
        if (!all[id]) throw new StoryboardApiError("Not found", 404);
        if (revision !== at.revision) throw new StoryboardRevisionConflict("Changed", got(id).project as never);
        Object.assign(at, { brief, revision: at.revision + 1 });
        at.saves.push(brief);
        return got(id);
      };
      if (how === "none") save();
      await new Promise((resolve) => setTimeout(resolve, ms));
      if (how !== "ok") throw new Error("Request timed out");
      return save();
    });
    return { all, answers, p1: all.p1, got };
  }
  /** Draws the brief's field as the page does: the words in it. */
  function brief(hook: Hook): string {
    const { typed, project } = hook.now;
    typed!.attach(BRIEF, project!.plan!.brief!, {});
    typed!.see(project!);
    return typed!.read(BRIEF)?.text ?? project!.plan!.brief!;
  }
  async function open(id = "p1") {
    const hook = page(id);
    await flush();
    brief(hook);
    return hook;
  }
  /** Types in the brief, and leaves for the list: the field goes with its words in it. */
  async function typeAndLeave(hook: Hook, text?: string) {
    if (text) hook.now.typed!.type(BRIEF, text);
    hook.now.typed!.leave(BRIEF);
    hook.unmount();
    await flush();
  }
  /** Opens it again; it shows at once, whatever is on its way. */
  async function openAtOnce(id = "p1") {
    const hook = page(id);
    await flush();
    expect(hook.now.project, "shown within 10 ms").not.toBeNull();
    expect(hook.now.loading).toBe(false);
    return hook;
  }
  async function delivered(at: ReturnType<typeof backend>, hook: Hook, saves: string[]) {
    await wait(200_000);
    expect(at.p1.saves).toEqual(saves);
    expect(hook.now.project!.plan!.brief).toBe(at.p1.brief);
    expect(brief(hook)).toBe(at.p1.brief);
    expect(hook.now.typed!.read(BRIEF)?.failed ?? false).toBe(false);
    expect(hook.now.notice).toBeNull();
    expect(kept()).not.toHaveProperty("p1");
    hook.unmount();
  }

  it.each<[string, "ok" | "none" | "away", number, number, string[]]>([
    ["a slow save", "ok", 6_000, 5_000, ["mine"]],
    ["a save the backend never takes", "away", 120_000, 1_000, ["mine"]],
    ["a save the backend takes and never answers", "none", 120_000, 1_000, ["mine"]],
  ])("shows at once with the words in their field, behind %s; it is saved once", async (_what, how, ms, after, saves) => {
    const at = backend();
    const first = await open();
    at.answers.push([how, ms]);
    await typeAndLeave(first, "mine");
    await wait(after);
    const second = await openAtOnce();
    expect(brief(second)).toBe("mine");
    expect(api.runStoryboardOp).toHaveBeenCalledTimes(1);
    await delivered(at, second, saves);
  });

  it("shows at once behind Time the lyrics, which keeps its place before the words", async () => {
    const at = backend();
    const first = await open();
    const timed = first.now.call!(async () => {
      const { revision } = at.p1;
      await new Promise((resolve) => setTimeout(resolve, 90_000));
      expect(at.p1.revision).toBe(revision); // a save in between would have it refused, and its work lost
      at.p1.revision += 1;
      return at.got("p1") as never;
    });
    await typeAndLeave(first, "mine");
    await wait(3_000);
    const second = await openAtOnce();
    expect(brief(second)).toBe("mine");
    expect(api.runStoryboardOp).not.toHaveBeenCalled();
    await wait(90_000);
    expect(await timed).toBe(true);
    expect(api.runStoryboardOp).toHaveBeenCalledTimes(1);
    await delivered(at, second, ["mine"]);
  });

  it("left and opened twice, with more typed each time", async () => {
    const at = backend();
    const first = await open();
    at.answers.push(["ok", 6_000]);
    await typeAndLeave(first, "one");
    const second = await openAtOnce();
    expect(brief(second)).toBe("one");
    await typeAndLeave(second, "one, two");
    const third = await openAtOnce();
    expect(brief(third)).toBe("one, two");
    await typeAndLeave(third);
    const last = await openAtOnce();
    expect(brief(last)).toBe("one, two");
    api.getStoryboardProject.mockImplementation(async (id: string) => {
      await new Promise((resolve) => setTimeout(resolve, 50));
      return at.got(id);
    });
    await delivered(at, last, ["one", "one, two"]);
    expect(api.runStoryboardOp).toHaveBeenCalledTimes(2); // none refused and sent again
  });

  it("a save that lands while the project is read again: the older text that arrives does not take the words' place", async () => {
    const at = backend();
    const first = await open();
    at.answers.push(["ok", 1_000]);
    await typeAndLeave(first, "mine");
    const older = at.got("p1");
    api.getStoryboardProject.mockImplementationOnce(() => new Promise((resolve) => setTimeout(() => resolve(older), 2_000)));
    const second = page();
    await wait(2_000);
    await flush();
    expect(at.p1.saves).toEqual(["mine"]);
    expect(brief(second)).toBe("mine");
    await delivered(at, second, ["mine"]);
  });

  it("another window's change meanwhile waits beside the words, which are saved on top of it", async () => {
    const at = backend();
    const first = await open();
    at.answers.push(["away", 120_000]);
    await typeAndLeave(first, "mine");
    Object.assign(at.p1, { brief: "theirs", revision: 9 });
    const second = await openAtOnce();
    expect(brief(second)).toBe("mine");
    expect(second.now.typed!.read(BRIEF)!.theirs).toEqual(["theirs"]);
    await wait(130_000);
    expect(at.p1.saves).toEqual(["mine"]);
    second.now.typed!.keepMine(BRIEF);
    await delivered(at, second, ["mine"]);
  });

  it("another's text beside the field is there until the project is left, and not when it is opened again", async () => {
    const at = backend();
    const first = await open();
    first.now.typed!.type(BRIEF, "mine");
    Object.assign(at.p1, { brief: "theirs", revision: 9 });
    await first.now.reload();
    await flush();
    brief(first);
    expect(first.now.typed!.read(BRIEF)!.theirs).toEqual(["theirs"]);
    await typeAndLeave(first);
    const second = await openAtOnce();
    expect(brief(second)).toBe("mine");
    expect(second.now.typed!.read(BRIEF)?.theirs ?? []).toEqual([]);
    await delivered(at, second, ["mine"]);
  });

  it("two projects one after the other: neither waits for the other's save, and each keeps its own words", async () => {
    const at = backend();
    const first = await open("p1");
    at.answers.push(["away", 120_000]);
    await typeAndLeave(first, "mine");
    const other = await openAtOnce("p2");
    expect(brief(other)).toBe("old");
    await typeAndLeave(other, "the other film");
    expect(at.all.p2.saves).toEqual(["the other film"]);
    const again = await openAtOnce("p1");
    expect(brief(again)).toBe("mine");
    await delivered(at, again, ["mine"]);
    expect(at.all.p2.brief).toBe("the other film");
  });

  it("words given up stay given up, also when their save was still on its way from the page before", async () => {
    for (const how of ["away", "none", "ok"] as const) {
      const at = backend();
      const first = await open();
      at.answers.push(["away", 0], [how, 50_000]);
      await typeAndLeave(first, "mine");
      await wait(1_000); // sent again
      const second = await openAtOnce();
      expect(second.now.typed!.read(BRIEF)).toMatchObject({ text: "mine", failed: true });
      second.now.typed!.discard(BRIEF);
      await flush();
      expect(brief(second)).toBe("old");
      await delivered(at, second, how === "away" ? [] : ["mine", "old"]);
      expect(at.p1.brief).toBe("old");
    }
  });

  it("words not saved yet are still saved while the list is open", async () => {
    const at = backend();
    const first = await open();
    at.answers.push(["away", 0], ["away", 0]);
    await typeAndLeave(first, "mine");
    await wait(60_000);
    expect(at.p1.saves).toEqual(["mine"]);
    expect(kept()).not.toHaveProperty("p1");
  });

  it("deleted from the list with a save on its way: nothing more is sent, its words do not come back, and its page says it is gone", async () => {
    const at = backend();
    const first = await open();
    at.answers.push(["away", 0], ["away", 30_000]);
    await typeAndLeave(first, "mine");
    await wait(1_000);
    let answer: () => void;
    void first.now.call!(() => new Promise((resolve) => { answer = () => resolve(at.got("p1") as never); }));
    await wait(30_000); // the second try is over; the third waits behind that change
    await wait(1_000);
    expect(api.runStoryboardOp).toHaveBeenCalledTimes(2);
    expect(kept()).toHaveProperty("p1");
    vi.stubGlobal("document", Object.assign(new EventTarget(), { querySelector: () => null }));
    vi.stubGlobal("requestAnimationFrame", () => 0);
    const list = mountHook(() => ProjectListTab({ backendOnline: true, onOpenProject: () => undefined }));
    find(list.now, ProjectCard).onDelete();
    await flush();
    find(list.now, ConfirmDialog).onConfirm();
    await flush();
    answer!(); // the change in front of the save
    delete at.all.p1;
    await flush();
    const gone = page();
    await flush();
    expect(gone.now.notFound).toBe(true);
    await wait(200_000);
    expect(api.runStoryboardOp).toHaveBeenCalledTimes(2);
    expect(kept()).not.toHaveProperty("p1");
    for (const one of [list, gone]) one.unmount();
  });
});

/** The props of the first element of this component in what was drawn. */
function find(node: ReactNode, type: unknown): Record<string, () => void> {
  const all: ReactNode[] = [node];
  while (all.length > 0) {
    const one = all.shift();
    if (Array.isArray(one)) all.push(...one);
    else if (one && typeof one === "object" && "props" in one) {
      const { type: is, props } = one as ReactElement<{ children?: ReactNode }>;
      if (is === type) return props as never;
      all.push(props.children);
    }
  }
  throw new Error("not on the page");
}
